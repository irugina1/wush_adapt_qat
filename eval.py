import json
import logging
import os
import random
import re

import fire
import pandas as pd
import torch
import torch.distributed as dist
import wandb
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import preprocessing
from llmfoundry_utils import configure_sdpa_backend, dtype_from_str
from qllmt.distributed import (
    env_global_rank,
    init_distributed,
    is_distributed,
    shutdown_distributed,
)

WANDB_ENTITY = os.environ.get('WANDB_ENTITY', None)
WANDB_PROJECT = os.environ.get('WANDB_PROJECT', None)


# Long-CoT evals need a real generation budget; the legacy tasks keep
# max_length=512 (total, prompt included) exactly — changing it would perturb
# comparability with recorded results.
GEN_MAX_NEW_TOKENS = {'math500': 16384}


def batch_eval(model, tokenizer, dataset_name, batch, collect_raw=False):
    preprocess_fn = getattr(preprocessing, f'{dataset_name}_preprocessing_function')
    chat_text = [preprocess_fn({'input': inp, 'output': ''})['prompt'] for inp in batch]

    if dataset_name in GEN_MAX_NEW_TOKENS:
        # Long-CoT protocol, matching downstream/thinking/
        # run_gen_evals.py: greedy decoding makes thinking-mode models fall
        # into repetition loops, so sample with Qwen3's recommended settings.
        gen_kwargs = {'max_new_tokens': GEN_MAX_NEW_TOKENS[dataset_name],
                      'do_sample': True, 'temperature': 0.6, 'top_p': 0.95, 'top_k': 20}
    else:
        gen_kwargs = {'max_length': 512, 'do_sample': False, 'top_p': None, 'temperature': None}
    model_inputs = tokenizer(chat_text, return_tensors="pt", padding=True).to("cuda")
    generated_ids = model.generate(
        **model_inputs,
        **gen_kwargs, num_beams=1,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, bos_token_id=tokenizer.bos_token_id
    )
    # Decoding the full sequences is only useful for write-out; skip it (and
    # the all-gather of the raw texts downstream) unless it was asked for.
    results_raw = tokenizer.batch_decode(generated_ids, skip_special_tokens=False) if collect_raw else []

    generated_ids = generated_ids[..., model_inputs['input_ids'].shape[-1]:]
    results = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
    results = [res.strip() for res in results]

    return results, results_raw


def extract_gsm8k_answer(text):
    """Extract the final number from a GSM8K-style response (the '####'
    section first if present)."""
    if '####' in text:
        text = text.split('####')[-1]
    numbers = re.findall(r'-?\d+(?:,\d{3})*(?:\.\d+)?', text.replace(',', ''))
    return numbers[-1].strip() if numbers else text.strip()


def extract_boxed_answer(text):
    """Content of the last \\boxed{...} in the text (brace-matched), or None."""
    start = text.rfind('\\boxed{')
    if start == -1:
        return None
    i = start + len('\\boxed{')
    depth = 1
    for j in range(i, len(text)):
        if text[j] == '{':
            depth += 1
        elif text[j] == '}':
            depth -= 1
            if depth == 0:
                return text[i:j]
    return None


def normalize_math_answer(ans):
    """Light LaTeX normalization for string comparison — not CAS equivalence
    (1/2 vs \\frac{1}{2} still differ). Acceptable against MATH-500's
    canonical answers, which R1-style traces reproduce format-faithfully."""
    if ans is None:
        return None
    s = ans.strip()
    for tok in ('\\left', '\\right', '\\!', '\\,', '\\;', '~', ' '):
        s = s.replace(tok, '')
    s = s.replace('\\dfrac', '\\frac').replace('\\tfrac', '\\frac')
    s = s.replace('^{\\circ}', '').replace('^\\circ', '')
    return s.strip('$').rstrip('.')


def parse_viggo(text):
    """Parse 'fn_name(attr1[val1], attr2[val2])' robustly."""
    text = text.strip()
    match = re.match(r'(\w+)\((.*)\)$', text, re.DOTALL)
    if not match:
        return None, []
    fn = match.group(1).strip()
    attrs_str = match.group(2)
    # Split on commas that are NOT inside brackets
    attrs = re.split(r',\s*(?![^\[]*\])', attrs_str)
    attrs = sorted([a.strip() for a in attrs if a.strip()])
    return fn, attrs

def normalize_sql(sql):
    sql = sql.lower().strip()
    sql = re.sub(r'\s+', ' ', sql)
    sql = re.sub(r'\s*([(),])\s*', r'\1', sql)
    return sql

def is_correct_original(pred, label, dataset_name):
    """HALO's original scoring (scripts/eval.py on HALO main), verbatim — exact
    string match after minimal splitting. Kept so new runs can be compared
    against the paper's numbers; `is_correct_lenient` is the current rule."""
    pred, label = pred.strip(), label.strip()
    if dataset_name == 'gsm8k':
        return pred.split('####')[-1].strip() == label.split('####')[-1].strip()
    elif dataset_name == 'viggo':
        pred_fn = pred.split('(')[0]
        true_fn = label.split('(')[0]
        if pred_fn != true_fn:
            return False
        fn = true_fn
        pred_attrs = sorted([p.strip() for p in pred.replace(fn, '').strip('()').split(',')])
        label_attrs = sorted([l.strip() for l in label.replace(fn, '').strip('()').split(',')])
        return len(pred_attrs) == len(label_attrs) and all([p == l for p, l in zip(pred_attrs, label_attrs)])
    elif dataset_name == 'sql':
        return pred == label
    elif dataset_name == 'math500':
        # exact boxed-string match; 'lenient' adds the LaTeX normalization
        boxed = extract_boxed_answer(pred)
        return boxed is not None and boxed.strip() == label.strip()


def is_correct_lenient(pred, label, dataset_name):
    """Current scoring: gsm8k compares the last number (the chat template's
    <|im_end|> is not a special token for base Llama-3, so exact match fails on
    '1750<|im_end|>'); viggo parses attributes without splitting inside [...];
    sql compares whitespace/case-normalized strings."""
    pred, label = pred.strip(), label.strip()
    if dataset_name == 'gsm8k':
        pred_answer = extract_gsm8k_answer(pred)
        label_answer = extract_gsm8k_answer(label)
        return pred_answer == label_answer
    elif dataset_name == 'viggo':
        pred_fn, pred_attrs = parse_viggo(pred)
        label_fn, label_attrs = parse_viggo(label)
        if pred_fn is None or label_fn is None:
            return False
        return pred_fn == label_fn and pred_attrs == label_attrs
    elif dataset_name == 'sql':
        return normalize_sql(pred) == normalize_sql(label)
    elif dataset_name == 'math500':
        boxed = normalize_math_answer(extract_boxed_answer(pred))
        return boxed is not None and boxed == normalize_math_answer(label)


@torch.no_grad()
def eval(model, tokenizer, dataset_name, subsample=None, batch_size=8, distributed=None,
         collect_raw=False, seed=42):
    """Returns ({'acc_original': float, 'acc_lenient': float}, raw_texts, per-sample
    dicts with both verdicts, labels). 'original' is HALO's scoring, 'lenient' the
    current one — see is_correct_original / is_correct_lenient.

    distributed=None sniffs WORLD_SIZE (standalone torchrun eval.py runs);
    pass distributed=False explicitly if ever calling from a single rank of an
    already-initialized process group, or this rank would shard the dataset
    and block in gather collectives the other ranks never join. Under
    torchrun, per-sample outputs are gathered to rank 0 only — non-main ranks
    return their local shard's results and metrics (main() only uses rank
    0's)."""
    use_dist = is_distributed() if distributed is None else bool(distributed)
    if dataset_name == 'sql':
        sql_valid_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 'data/sql/valid.jsonl'
        )
        dataset = load_dataset('json',
                               data_files=sql_valid_path,
                               split="train")
        dataset = dataset.map(
            lambda example: {
                'inp': example['messages'][0]['content'],
                'label': example['messages'][1]['content'],
            }, remove_columns=['messages'])
    elif dataset_name == 'viggo':
        dataset = load_dataset('GEM/viggo', split='validation')
        dataset = dataset.map(
            lambda example: {
                'inp': example['target'],
                'label': example['meaning_representation']
            })
    elif dataset_name == 'gsm8k':
        dataset = load_dataset('gsm8k', 'main', split='test')
        dataset = dataset.map(
            lambda example: {
                'inp': example['question'],
                'label': example['answer']
            })
    elif dataset_name == 'math500':
        dataset = load_dataset('HuggingFaceH4/MATH-500', split='test')
        dataset = dataset.map(
            lambda example: {
                'inp': example['problem'],
                'label': example['answer']
            })
    else:
        assert False, f"Unknown dataset {dataset_name}"

    if subsample is not None:
        assert type(subsample) == int, "subsample must be an integer"
        assert subsample <= len(dataset), "subsample must be less than the dataset size"
        assert subsample > 0, "subsample must be greater than 0"
        # Seeded RNG so all ranks pick the same subset before sharding.
        rng = random.Random(42)
        dataset = dataset.select(rng.sample(range(len(dataset)), subsample))

    if use_dist:
        rank, world_size = dist.get_rank(), dist.get_world_size()
        dataset = dataset.shard(num_shards=world_size, index=rank, contiguous=True)
    else:
        rank = 0

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # Reproducible sampled decoding (math500); rank offset so shards don't
    # share a generator stream. `seed` (default 42) selects an independent
    # sampling pass; the --subsample subset above stays fixed at Random(42).
    torch.manual_seed(seed + rank)

    results = []
    results_raw = []
    labels_all = []
    for batch in tqdm(dataloader, disable=rank != 0):
        preds, preds_raw = batch_eval(model, tokenizer, dataset_name, batch['inp'], collect_raw=collect_raw)
        labels = batch['label']
        results.extend([
            {'correct_original': is_correct_original(pred, label, dataset_name),
             'correct_lenient': is_correct_lenient(pred, label, dataset_name)}
            for pred, label in zip(preds, labels)
        ])
        results_raw.extend(preds_raw)
        labels_all.extend(labels)

    if use_dist:
        # Gather to rank 0 only: results_raw carries every generated text, and
        # an all-gather would replicate the whole dataset's generations onto
        # every rank just for N-1 of them to discard.
        # gather_object is NCCL's first point-to-point op in this process, and
        # its transport buffers are cudaMalloc'd outside torch's caching
        # allocator: after a 16k-token generation pass the allocator holds
        # nearly the whole GPU, and the gather then dies with 'NCCL Error 1:
        # unhandled cuda error' — three ~3 h WUSH-G128 evals were lost that way
        # on 2026-09-22. Hand the cache back first.
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        world_size = dist.get_world_size()
        gathered_results = [None] * world_size if rank == 0 else None
        gathered_labels = [None] * world_size if rank == 0 else None
        dist.gather_object(results, gathered_results, dst=0)
        dist.gather_object(labels_all, gathered_labels, dst=0)
        if collect_raw:
            gathered_raw = [None] * world_size if rank == 0 else None
            dist.gather_object(results_raw, gathered_raw, dst=0)
        if rank == 0:
            results = [x for sub in gathered_results for x in sub]
            labels_all = [x for sub in gathered_labels for x in sub]
            if collect_raw:
                results_raw = [x for sub in gathered_raw for x in sub]

    # max(.., 1): under torchrun a rank's shard can be empty (num_shards >
    # len(dataset) after a small --subsample); its metrics are garbage but
    # unused — only rank 0's (gathered) results matter — and a
    # ZeroDivisionError here would kill the job after a successful gather.
    metrics = {
        'acc_original': sum(r['correct_original'] for r in results) / max(len(results), 1),
        'acc_lenient': sum(r['correct_lenient'] for r in results) / max(len(results), 1),
    }
    return metrics, results_raw, results, labels_all


def load_model(model_path, precision):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from checkpointer import wrap_from_pretrained

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.padding_side = 'left'
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.pad_token = tokenizer.eos_token
    # Shares train.py's vocabulary (bf16/bfloat16/...); a silent fp32 fallback
    # would corrupt quantization-eval comparisons.
    dtype = dtype_from_str(precision)
    if os.path.exists(os.path.join(model_path, 'adapter_config.json')):
        print('Loading PEFT model...')
        from peft import AutoPeftModelForCausalLM
        model = AutoPeftModelForCausalLM.from_pretrained(
            model_path,
            device_map='cpu',
            torch_dtype=dtype,
            trust_remote_code=True,
            use_auth_token=True,
            attn_implementation='sdpa',
            use_cache=True
        )
        print(model.config)
        print(model.peft_config)
    else:
        print('Loading base model...')
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map='cpu',
            torch_dtype=dtype,
            trust_remote_code=True,
            use_auth_token=True,
            attn_implementation='sdpa',
            use_cache=True
        )
        wrap_from_pretrained(model, model_path)
        # Online (non-'_fixed') WUSH kernels recompute per-layer transforms
        # from every forward's activations; under generate that means
        # pad-contaminated grams at prefill (no token mask is set here) and a
        # one-token gram per decode step. Refuse instead of silently
        # evaluating degraded numerics (README: use _fixed kernels for
        # anything that generates).
        from qllmt.nn.walo_linear import WaloLinear
        online = [n for n, m in model.named_modules()
                  if isinstance(m, WaloLinear) and m.spec.is_wush and not m.spec.fixed]
        if online:
            raise ValueError(
                f'{model_path} was trained with an online (non-_fixed) WUSH kernel '
                f'({len(online)} layers, e.g. {online[0]}); eval.py only supports '
                f'transform-caching kernels. Retrain with a _fixed kernel spec.')

    model.eval()
    # WaloLinear keeps its fp32 T_x/T_w buffers through these casts.
    model.cuda()
    model.to(dtype=dtype)
    return model, tokenizer


def auto_batch_size():
    # current_device, not 0: under torchrun each rank must size for its own
    # card (device 0's memory on a heterogeneous node would OOM smaller ranks)
    gpu_mem = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 1024 ** 3
    if gpu_mem < 25:
        batch_size = 12
    elif gpu_mem < 50:
        batch_size = 32
    else:
        batch_size = 64
    return batch_size


def main(
        model_path,
        dataset,
        precision='bf16',
        subsample=None,
        force=False,
        write_out=True,
        batch_size='auto',
        seed=42,
):
    """seed: sampling seed (rank r uses seed + r). The default 42 writes
    eval.txt / eval.jsonl as before; any other seed is a repeated decoding pass
    and writes eval_seed<seed>.txt / .jsonl next to them. A --subsample run
    appends _sub<n> to the name, so a partial smoke eval is never mistaken for
    (or blocks) the full one. Only the canonical full seed-42 eval updates wandb."""
    seed = int(seed)
    init_distributed()
    configure_sdpa_backend(logging.getLogger(__name__))
    is_main = env_global_rank() == 0
    if is_distributed():
        # NCCL initializes its communicator lazily at the first collective —
        # which for eval is the results gather AFTER the whole generation
        # pass. Force it now so a sick node environment (e.g. exhausted
        # /dev/shm) fails in seconds, not after an hour of generation.
        dist.barrier()
    try:
        if batch_size == 'auto':
            batch_size = auto_batch_size()
            if dataset in GEN_MAX_NEW_TOKENS:
                # the KV cache of an 8k-token generation budget dwarfs the
                # prompt-only footprint the tiers above were sized for
                batch_size = min(batch_size, 16)
            if is_main:
                print(f'Auto batch size: {batch_size}')
        stem = 'eval' if seed == 42 else f'eval_seed{seed}'
        if subsample is not None:
            stem += f'_sub{int(subsample)}'
        out_path = os.path.join(model_path, stem + '.txt')
        canonical = seed == 42 and subsample is None
        if os.path.exists(out_path) and not force:
            if is_main:
                print('evaluation already exists, skipping evaluation...')
        else:
            if is_main:
                print(f'Evaluating {model_path} on {dataset}...')
            model, tokenizer = load_model(model_path, precision)
            acc, results_raw, results, labels = eval(
                model, tokenizer, dataset, subsample=subsample, batch_size=batch_size,
                collect_raw=write_out, seed=seed)
            if is_main:
                with open(out_path, 'w') as f:
                    metric = {f'{dataset}/validation_{k}': v for k, v in acc.items()}
                    print(metric)
                    json.dump(metric, f)

                if write_out:
                    df = pd.DataFrame({
                        'results_raw': results_raw,
                        'correct_original': [r['correct_original'] for r in results],
                        'correct_lenient': [r['correct_lenient'] for r in results],
                        'labels': labels,
                    })
                    df.to_json(out_path.replace('.txt', '.jsonl'), orient='records', lines=True)

        if is_main and WANDB_PROJECT is not None and canonical:
            print('Updating wandb...')
            with open(out_path, 'r') as f:
                metric = json.load(f)
            acc_original = metric.get(f'{dataset}/validation_acc_original')
            acc_lenient = metric.get(f'{dataset}/validation_acc_lenient')
            run_name = os.path.basename(model_path.rstrip('/'))
            if acc_original is None:
                # e.g. a legacy eval.txt (single 'validation_acc' key) inherited
                # through the skip-if-exists path above
                print(f'wandb update skipped: {out_path} has no '
                      f'{dataset}/validation_acc_original (legacy format? re-run with --force)')
            else:
                api = wandb.Api()
                runs = api.runs(path=f"{WANDB_ENTITY}/{WANDB_PROJECT}",
                                filters={"display_name": run_name})
                if not runs:
                    print(f'wandb update skipped: no run named {run_name!r} in {WANDB_PROJECT}')
                else:
                    run = runs[0]
                    run.summary["eval_acc_original"] = acc_original
                    run.summary["eval_acc_lenient"] = acc_lenient
                    run.summary.update()
                    run.update()
        if is_main:
            print('Done!')
    finally:
        shutdown_distributed()


if __name__ == '__main__':
    fire.Fire(main)
