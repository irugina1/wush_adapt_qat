"""Generative-with-thinking evals where transform differences should show:
MATH-500 (all 500) and MMLU-Pro (fixed 500-question subset). Plus two cheap
loglikelihood adds for QUASAR-table parity: arc_easy, truthfulqa_mc2.

Same protocol as the GSM8K tier in run_downstream.py: chat template, thinking
enabled, temp 0.6 / top_p 0.95 / top_k 20, answer parsed after </think>.
MATH scoring is normalized-string match on \\boxed{...} — imperfect for exotic
LaTeX but identical across models, so relative comparisons are clean.

Usage: python run_gen_evals.py --model_path=<ckpt|teacher> --tag=<name> [--smoke=True]
Writes <OUT>/<tag>.gen.json
"""
import json
import os
import re
import sys

import fire
import torch

# Repo root comes from this file's location; results go to QAD_DOWNSTREAM_OUT
# (default: <repo>/results/downstream/thinking).
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
OUT = os.environ.get('QAD_DOWNSTREAM_OUT') or os.path.join(_ROOT, 'results', 'downstream', 'thinking')
sys.path.insert(0, _ROOT)   # eval.py
sys.path.insert(0, _HERE)   # run_downstream
os.makedirs(OUT, exist_ok=True)

MAX_NEW = int(os.environ.get('GEN_MAX_NEW', 8192))
BS = int(os.environ.get('GEN_BS', 16))


def load(model_path):
    from run_downstream import load as _load
    return _load(model_path)


def chat(tok, q):
    return tok.apply_chat_template([{'role': 'user', 'content': q}],
                                   tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(model, tok, questions, ckpt=None):
    tok.padding_side = 'left'
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    torch.manual_seed(0)
    texts = []
    if ckpt and os.path.exists(ckpt):
        lines = open(ckpt).read().splitlines()
        for l in lines:
            try:
                texts.append(json.loads(l)['text'])
            except (json.JSONDecodeError, KeyError):
                break  # truncated tail from a mid-append kill; regenerate from here
        if len(texts) < len(questions):
            # resume on a batch boundary: a ckpt written at a different BS would
            # otherwise skip questions and misalign every later text/answer pair
            texts = texts[:len(texts) - len(texts) % BS]
        if len(texts) < len(lines):
            with open(ckpt, 'w') as f:  # drop the dead tail so future resumes align
                f.writelines(json.dumps({'text': t}) + '\n' for t in texts)
        print(f'  resuming from {len(texts)} checkpointed generations', flush=True)
    for start in range(len(texts), len(questions), BS):
        batch = [chat(tok, q) for q in questions[start:start + BS]]
        inputs = tok(batch, return_tensors='pt', padding=True, truncation=True,
                     max_length=4096).to('cuda')
        gen = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=True,
                             temperature=0.6, top_p=0.95, top_k=20, use_cache=True,
                             pad_token_id=tok.pad_token_id)
        new = tok.batch_decode(gen[:, inputs['input_ids'].shape[1]:],
                               skip_special_tokens=False)
        texts += new
        if ckpt:
            with open(ckpt, 'a') as f:
                for t in new:
                    f.write(json.dumps({'text': t}) + '\n')
        print(f'  generated {min(start + BS, len(questions))}/{len(questions)}', flush=True)
    return texts[:len(questions)]


def after_think(text):
    return text.split('</think>')[-1] if '</think>' in text else text


def boxed(text):
    m = re.findall(r'\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}', text)
    return m[-1] if m else None


def boxed_letter(text, letters):
    """Final-answer letter from the boxed content, tolerating LaTeX wrappers:
    drop command names and braces first — a bare [A-J] search on
    \\boxed{\\text{B}} would return the 'E' in 'text'."""
    b = boxed(after_think(text)) or ''
    b = re.sub(r'\\[A-Za-z]+', ' ', b).replace('{', ' ').replace('}', ' ')
    m = re.search(rf'\b([{letters}])\b', b.upper())
    return m.group(1) if m else None


def norm_math(s):
    if s is None:
        return None
    s = s.strip().strip('$').replace(' ', '').replace('\\left', '').replace('\\right', '')
    s = s.replace('\\!', '').replace('\\,', '').replace('dfrac', 'frac').replace('tfrac', 'frac')
    s = re.sub(r'\\text\{[^}]*\}', '', s).rstrip('.')
    return s or None


def run_math500(model, tok, n=None, record_path=None):
    from datasets import load_dataset
    ds = load_dataset('HuggingFaceH4/MATH-500', split='test')
    if n:
        ds = ds.select(range(n))
    qs = [q + '\nPlease reason step by step, and put your final answer within \\boxed{}.'
          for q in ds['problem']]
    texts = generate(model, tok, qs, ckpt=run_math500.ckpt)
    records = []
    for t, a in zip(texts, ds['answer']):
        p = norm_math(boxed(after_think(t)))
        records.append(int(p is not None and p == norm_math(a)))
    if record_path:
        with open(record_path, 'w') as f:
            json.dump({'correct': records}, f)
    return {'acc': sum(records) / len(ds), 'n': len(ds)}


def run_mmlu_pro(model, tok, n=500, record_path=None):
    from datasets import load_dataset
    ds = load_dataset('TIGER-Lab/MMLU-Pro', split='test').shuffle(seed=0).select(range(n))
    qs = []
    for r in ds:
        opts = '\n'.join(f'{chr(65 + i)}. {o}' for i, o in enumerate(r['options']))
        qs.append(f"{r['question']}\n\nOptions:\n{opts}\n\nPlease reason step by step, "
                  "and give your final answer as a single letter within \\boxed{}.")
    ck = os.environ.get('MMLUPRO_CKPT')
    texts = generate(model, tok, qs, ckpt=ck)
    records = [int(boxed_letter(t, 'A-J') == r['answer']) for t, r in zip(texts, ds)]
    if record_path:
        with open(record_path, 'w') as f:
            json.dump({'correct': records}, f)
    return {'acc': sum(records) / len(ds), 'n': len(ds)}


def run_gpqa(model, tok, n=198, record_path=None):
    """GPQA-Diamond, generative with thinking. Options shuffled per question
    (seed 0). Gated dataset: requires accepted terms on the HF hub."""
    import random
    from datasets import load_dataset
    ds = load_dataset('Idavidrein/gpqa', 'gpqa_diamond', split='train').select(range(n))
    rng = random.Random(0)
    qs, gold = [], []
    for r in ds:
        opts = [r['Correct Answer'], r['Incorrect Answer 1'],
                r['Incorrect Answer 2'], r['Incorrect Answer 3']]
        order = rng.sample(range(4), 4)
        gold.append('ABCD'[order.index(0)])
        body = '\n'.join(f'{c}. {opts[i].strip()}' for c, i in zip('ABCD', order))
        qs.append(f"{r['Question']}\n\nOptions:\n{body}\n\nPlease reason step by "
                  "step, and give your final answer as a single letter within \\boxed{}.")
    texts = generate(model, tok, qs, ckpt=os.environ.get('GPQA_CKPT'))
    records = [int(boxed_letter(t, 'A-D') == g) for t, g in zip(texts, gold)]
    if record_path:
        with open(record_path, 'w') as f:
            json.dump({'correct': records}, f)
    return {'acc': sum(records) / len(records), 'n': len(records)}


def run_ll_extras(model, tok, limit=None):
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=16)
    res = lm_eval.simple_evaluate(model=lm, tasks=['arc_easy', 'truthfulqa_mc2'], limit=limit)
    return {'arc_easy': res['results']['arc_easy'].get('acc_norm,none'),
            'truthfulqa_mc2': res['results']['truthfulqa_mc2'].get('acc,none')}


def main(model_path, tag, smoke=False, base_model=None, mmlu_pro_only=False):
    import run_downstream
    if base_model:
        run_downstream.TEACHER = base_model
    os.environ['MODEL'] = run_downstream.TEACHER
    out_path = os.path.join(OUT, f'{tag}.gen.json')
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}
    results['model_path'] = str(model_path)

    def save():
        # re-read + merge: a concurrent array job for this tag (gpqa vs 32k)
        # may have added keys since our startup snapshot — never clobber them
        merged = json.load(open(out_path)) if os.path.exists(out_path) else {}
        merged.update(results)
        results.update(merged)
        with open(out_path, 'w') as f:
            json.dump(merged, f, indent=1)

    model, tok = load(model_path)
    # RUN_GPQA runs ONLY GPQA: its sbatch exports a 32k GEN_MAX_NEW without a
    # GEN_SUFFIX, so letting it backfill missing mmlu_pro/math500 would store
    # 32k-budget numbers under the 8k keys (silent protocol mixing).
    gpqa_only = bool(os.environ.get('RUN_GPQA'))
    sfx = os.environ.get('GEN_SUFFIX', '')
    if gpqa_only:
        if 'gpqa_diamond' not in results:
            results['gpqa_diamond'] = run_gpqa(model, tok, n=8 if smoke else 198,
                record_path=os.path.join(OUT, f'{tag}.gpqa.percq.json'))
            print('gpqa_diamond:', results['gpqa_diamond'], flush=True); save()
        print(f'saved {tag}.gen.json', flush=True)
        return
    if mmlu_pro_only:
        # forced rerun (overwrites the key): records the per-question vector
        # the original 8k run lacked, for paired McNemar tests
        results[f'mmlu_pro{sfx}'] = run_mmlu_pro(model, tok, n=8 if smoke else 500,
            record_path=os.path.join(OUT, f'{tag}.mmlu_pro{sfx}.percq.json'))
        print(f'mmlu_pro{sfx}:', results[f'mmlu_pro{sfx}'], flush=True); save()
        print(f'saved {tag}.gen.json', flush=True)
        return
    if 'll_extras' not in results:
        results['ll_extras'] = run_ll_extras(model, tok, limit=20 if smoke else None)
        print('ll_extras:', results['ll_extras'], flush=True); save()
    if f'mmlu_pro{sfx}' not in results:
        results[f'mmlu_pro{sfx}'] = run_mmlu_pro(model, tok, n=8 if smoke else 500,
            record_path=os.path.join(OUT, f'{tag}.mmlu_pro{sfx}.percq.json'))
        print(f'mmlu_pro{sfx}:', results[f'mmlu_pro{sfx}'], flush=True); save()
    if f'math500{sfx}' not in results:
        ckdir = os.path.expanduser('~/walo_artifacts/geneval_ckpts')
        os.makedirs(ckdir, exist_ok=True)
        run_math500.ckpt = os.path.join(ckdir, f'{tag}.math500{sfx}.jsonl')
        results[f'math500{sfx}'] = run_math500(model, tok, n=8 if smoke else None,
            record_path=os.path.join(OUT, f'{tag}.math500{sfx}.percq.json'))
        print(f'math500{sfx}:', results[f'math500{sfx}'], flush=True); save()
    print(f'saved {tag}.gen.json', flush=True)


if __name__ == '__main__':
    fire.Fire(main)
