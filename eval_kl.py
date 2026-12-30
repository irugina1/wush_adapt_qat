"""Teacher-student fidelity eval for QAD, after QUASAR (arXiv 2608.13966):
forward KL and top-1 agreement between a frozen full-precision teacher and a
(quantized) student on held-out samples, over response tokens only (prompt
tokens are masked, matching the training objective in train._distillation_loss).

  python eval_kl.py --student_path=checkpoints/qad-... \
      --teacher=Qwen/Qwen3-4B-Thinking-2507 [--split='train[99%:]'] [--num_samples=128]

Writes eval_kl.json next to the student weights (or to --output).
"""
import json
import os

import fire
import torch
import torch.nn.functional as F
from datasets import load_dataset
from tqdm.auto import tqdm

import preprocessing
from eval import load_model
from llmfoundry_utils import dtype_from_str


def _tokenize_batch(tokenizer, rows, max_seq_len):
    """rows: list of {'prompt','response'} -> padded input_ids/attention_mask
    plus labels with the prompt (and padding) masked to -100. Prompt and
    response are tokenized SEPARATELY and concatenated, matching llm-foundry's
    finetuning tokenization: tokenizing the concatenated string instead merges
    the boundary tokens (the Qwen3 thinking template's prompt-final and
    response-initial newlines fuse into one token), shifting the mask and
    feeding a token sequence training never saw."""
    input_ids, labels = [], []
    for row in rows:
        prompt_ids = tokenizer(row['prompt'], add_special_tokens=False)['input_ids']
        resp_ids = tokenizer(row['response'], add_special_tokens=False)['input_ids']
        full_ids = (prompt_ids + resp_ids)[:max_seq_len]
        lbl = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids):]
        input_ids.append(full_ids)
        labels.append(lbl)
    pad_id = tokenizer.pad_token_id
    max_len = max(len(ids) for ids in input_ids)
    batch = {
        'input_ids': torch.tensor([ids + [pad_id] * (max_len - len(ids)) for ids in input_ids]),
        'attention_mask': torch.tensor(
            [[1] * len(ids) + [0] * (max_len - len(ids)) for ids in input_ids]),
        'labels': torch.tensor([lbl + [-100] * (max_len - len(lbl)) for lbl in labels]),
    }
    return batch


@torch.no_grad()
def _fidelity_sums(student_logits, teacher_logits, labels, temperature, per_seq=False):
    """(sum of per-token forward KL * T^2, #agreeing top-1, #kept tokens) over
    the causally shifted response positions — the same objective as
    train._distillation_loss, accumulated as sums for a dataset-level mean.
    per_seq=True appends a fourth item: per-sequence [kl_sum, agree, n_tokens]
    lists (for bootstrap CIs over sequences); the three totals are unchanged."""
    mask2d = labels[..., 1:] != -100
    mask = mask2d.reshape(-1)
    s = student_logits[..., :-1, :].reshape(-1, student_logits.size(-1))[mask]
    t = teacher_logits[..., :-1, :].reshape(-1, teacher_logits.size(-1))[mask]
    if per_seq:
        row = torch.arange(labels.size(0), device=labels.device)[:, None].expand_as(mask2d).reshape(-1)[mask]
        seq_kl = torch.zeros(labels.size(0), dtype=torch.float64, device=labels.device)
        seq_ag = torch.zeros(labels.size(0), dtype=torch.long, device=labels.device)
    # chunk the kept rows: fp32 full-vocab buffers for all of them at once run
    # to tens of GB; mirror train._distillation_loss (fused fp32 log_softmax,
    # no division at the default T=1)
    kl_sum, agree = 0.0, 0
    for i in range(0, s.size(0), 2048):
        sc, tc = s[i:i + 2048], t[i:i + 2048]
        if temperature != 1.0:
            sc, tc = sc / temperature, tc / temperature
        log_s = F.log_softmax(sc, dim=-1, dtype=torch.float32)
        log_t = F.log_softmax(tc, dim=-1, dtype=torch.float32)
        kl_tok = log_t.exp() * (log_t - log_s)
        kl_sum += kl_tok.sum().item() * temperature ** 2
        ag_tok = sc.argmax(dim=-1) == tc.argmax(dim=-1)
        agree += ag_tok.sum().item()
        if per_seq:
            r = row[i:i + 2048]
            seq_kl.index_add_(0, r, kl_tok.sum(dim=-1).double() * temperature ** 2)
            seq_ag.index_add_(0, r, ag_tok.long())
    if per_seq:
        return kl_sum, agree, int(mask.sum().item()), [
            [k, a, n] for k, a, n in zip(seq_kl.tolist(), seq_ag.tolist(), mask2d.sum(dim=-1).tolist())]
    return kl_sum, agree, int(mask.sum().item())


def main(
    student_path: str,
    teacher: str,
    dataset: str = os.path.expanduser('~/walo_artifacts/data/openpb_clean'),
    split: str = 'train[99%:]',
    preprocessing_fn: str = 'openpb_preprocessing_function',
    num_samples: int = 128,
    max_seq_len: int = 4096,
    batch_size: int = 2,
    precision: str = 'bfloat16',
    temperature: float = 1.0,
    seed: int = 173,
    output: str = None,
    teacher_device: str = None,
    per_sequence_out: str = None,
):
    """teacher_device: put the teacher on another GPU (e.g. 'cuda:1') when student +
    teacher do not fit on one — a 32B pair is 128 GB before logits.
    num_samples<=0 evaluates the whole split. per_sequence_out: also write a
    JSON list of per-sequence [kl_sum, top1_agree, n_tokens] in shuffled order;
    the same split/seed gives every student the same sequences, so arms pair."""
    device = torch.device('cuda')
    t_device = torch.device(teacher_device) if teacher_device else device
    student, tokenizer = load_model(student_path, precision)
    student.to(device).eval()
    # no eval-mode quantized-weight cache: it would hold a second copy of the
    # student's weights (does not fit next to Qwen3-32B on one GPU); same numerics
    for m in student.modules():
        if hasattr(m, '_qwH_cache_enabled'):
            m._qwH_cache_enabled = False
            m._frozen_qwH_cache = None
    # build_teacher (not a raw from_pretrained): a local stage-A checkpoint
    # trained with a walo kernel loads as plain nn.Linear with zero errors but
    # wrong logits — build_teacher re-wraps it (and rejects LoRA adapters)
    from train import build_teacher
    teacher_model = build_teacher(teacher, dtype_from_str(precision)).to(t_device)

    # preprocessing.get_tokenizer (used inside the preprocessing fns) reads MODEL
    os.environ.setdefault('MODEL', teacher)
    prep = getattr(preprocessing, preprocessing_fn)
    data = load_dataset(dataset, split=split).shuffle(seed=seed)
    if num_samples > 0:
        data = data.select(range(num_samples))
    rows = [prep(x) for x in data]

    kl_sum, agree_sum, n_tokens = 0.0, 0, 0
    per_seq_rows = []
    for start in tqdm(range(0, len(rows), batch_size)):
        batch = _tokenize_batch(tokenizer, rows[start:start + batch_size], max_seq_len)
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop('labels')
        with torch.no_grad():
            s_logits = student(**batch).logits
            t_logits = teacher_model(**{k: v.to(t_device) for k, v in batch.items()}).logits
            if t_device != device:
                t_logits = t_logits.to(device)
        out = _fidelity_sums(s_logits, t_logits, labels, temperature, per_seq=bool(per_sequence_out))
        kl, agree, n = out[:3]
        if per_sequence_out:
            per_seq_rows.extend(out[3])
        kl_sum += kl
        agree_sum += agree
        n_tokens += n

    metrics = {
        'kl': kl_sum / max(n_tokens, 1),
        'top1_agreement': agree_sum / max(n_tokens, 1),
        'response_tokens': n_tokens,
        'num_samples': len(rows),
        'teacher': teacher,
        'student': student_path,
        'split': split,
        'temperature': temperature,
        'seed': seed,
    }
    print(json.dumps(metrics, indent=2))
    if per_sequence_out:
        with open(per_sequence_out, 'w') as f:
            json.dump(per_seq_rows, f)
        print(f'wrote {len(per_seq_rows)} per-sequence rows to {per_sequence_out}')
    out_path = output or os.path.join(student_path, 'eval_kl.json')
    with open(out_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f'wrote {out_path}')
    return metrics


if __name__ == '__main__':
    fire.Fire(main)
