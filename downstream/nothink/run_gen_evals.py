"""Generative evals for the Llama QAD finals (+ teacher), the non-thinking
counterpart of downstream/thinking/run_gen_evals.py (same prompts,
same parsers, same subsets -> cross-model comparable):
  MATH-500 (all 500): greedy pass@1 AND avg@K sampled (K=8, temp 0.6,
    top_p 0.9 = Llama's recommended sampling; QUASAR reports avg@32 for its
    reasoning models).
  MMLU-Pro: fixed 500-question subset (shuffle seed 0), greedy.
  GPQA-Diamond: all 198, options shuffled per question (seed 0), greedy.
Chat template, 0-shot, "reason step by step ... \\boxed{}" prompt, boxed parse.

Usage: python run_gen_evals.py --model_path=<ckpt|teacher> --tag=<name> [--smoke]
Writes <OUT>/<tag>.gen.json (merged) and per-question records <tag>.<task>.percq.json.
"""
import json
import os
import random
import re
import sys

import fire
import torch

# Repo root comes from this file's location; results go to QAD_DOWNSTREAM_OUT
# (default: <repo>/results/downstream/nothink).
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
OUT = os.environ.get('QAD_DOWNSTREAM_OUT') or os.path.join(_ROOT, 'results', 'downstream', 'nothink')
sys.path.insert(0, _ROOT)   # eval.py
sys.path.insert(0, _HERE)   # run_downstream
os.makedirs(OUT, exist_ok=True)

MAX_NEW = int(os.environ.get('GEN_MAX_NEW', 2048))
BS = int(os.environ.get('GEN_BS', 32))
MATH_K = int(os.environ.get('MATH_K', 8))
SUFFIX = 'Please reason step by step, and put your final answer within \\boxed{}.'


def chat(tok, q):
    return tok.apply_chat_template([{'role': 'user', 'content': q}],
                                   tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(model, tok, questions, sample=False, seed=0):
    tok.padding_side = 'left'
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    torch.manual_seed(seed)
    dec = dict(do_sample=True, temperature=0.6, top_p=0.9) if sample else dict(do_sample=False)
    texts = []
    for start in range(0, len(questions), BS):
        batch = [chat(tok, q) for q in questions[start:start + BS]]
        inputs = tok(batch, return_tensors='pt', padding=True, truncation=True,
                     max_length=4096, add_special_tokens=False).to('cuda')
        gen = model.generate(**inputs, max_new_tokens=MAX_NEW, use_cache=True,
                             pad_token_id=tok.pad_token_id, **dec)
        texts += tok.batch_decode(gen[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        print(f'  generated {min(start + BS, len(questions))}/{len(questions)}', flush=True)
    return texts


def boxed(text):
    m = re.findall(r'\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}', text)
    return m[-1] if m else None


def boxed_letter(text, letters):
    b = boxed(text) or ''
    b = re.sub(r'\\[A-Za-z]+', ' ', b).replace('{', ' ').replace('}', ' ')
    m = re.search(rf'\b([{letters}])\b', b.upper())
    if m:
        return m.group(1)
    # fallback: an unboxed "(The correct) answer is X" / "Answer: X" statement (last one wins)
    # letter case-sensitive and followed by end/punctuation so 'the answer is a ...' is not 'A'
    m = re.findall(rf'(?i:answer is|answer:)[\s:]*\**\(?([{letters}])\)?(?=$|[\s.,;:!)\]*])', text)
    return m[-1].upper() if m else None


def norm_math(s):
    if s is None:
        return None
    s = s.strip().strip('$').replace(' ', '').replace('\\left', '').replace('\\right', '')
    s = s.replace('\\!', '').replace('\\,', '').replace('dfrac', 'frac').replace('tfrac', 'frac')
    s = re.sub(r'\\text\{[^}]*\}', '', s).rstrip('.')
    return s or None


def _dump(path, rows):
    if path:
        with open(path, 'w') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')


def run_math500(model, tok, n=None, k=MATH_K, record_path=None, gens_path=None):
    from datasets import load_dataset
    ds = load_dataset('HuggingFaceH4/MATH-500', split='test')
    if n:
        ds = ds.select(range(n))
    qs = [q + '\n' + SUFFIX for q in ds['problem']]
    gold = [norm_math(a) for a in ds['answer']]

    def score(texts):
        return [int((p := norm_math(boxed(t))) is not None and p == g) for t, g in zip(texts, gold)]
    greedy_texts = generate(model, tok, qs)
    greedy = score(greedy_texts)
    sample_texts = []
    print(f'math500 greedy: {sum(greedy)/len(greedy):.3f}', flush=True)
    samples = []
    for s in range(k):
        sample_texts.append(generate(model, tok, qs, sample=True, seed=s))
        samples.append(score(sample_texts[-1]))
        print(f'math500 sample {s+1}/{k}: {sum(samples[-1])/len(gold):.3f}', flush=True)
    if record_path:
        with open(record_path, 'w') as f:
            json.dump({'correct': greedy, 'samples': samples}, f)
    _dump(gens_path, [{'i': i, 'problem': ds['problem'][i], 'gold': ds['answer'][i], 'greedy': greedy_texts[i],
                       'greedy_pred': boxed(greedy_texts[i]), 'samples': [st[i] for st in sample_texts]} for i in range(len(gold))])
    per_q = [sum(col) / k for col in zip(*samples)] if samples else []
    return {'acc': sum(greedy) / len(gold), 'n': len(gold),
            f'avg@{k}': (sum(per_q) / len(per_q)) if per_q else None,
            f'pass@{k}': (sum(1 for col in zip(*samples) if any(col)) / len(gold)) if samples else None,
            'k': k, 'sampling': 'temp 0.6 top_p 0.9'}


def run_mmlu_pro(model, tok, n=500, record_path=None, gens_path=None):
    from datasets import load_dataset
    ds = load_dataset('TIGER-Lab/MMLU-Pro', split='test').shuffle(seed=0).select(range(n))
    qs = []
    for r in ds:
        opts = '\n'.join(f'{chr(65 + i)}. {o}' for i, o in enumerate(r['options']))
        qs.append(f"{r['question']}\n\nOptions:\n{opts}\n\nPlease reason step by step, "
                  "and give your final answer as a single letter within \\boxed{}.")
    texts = generate(model, tok, qs)
    rec = [int(boxed_letter(t, 'A-J') == r['answer']) for t, r in zip(texts, ds)]
    _dump(gens_path, [{'i': i, 'question': r['question'], 'gold': r['answer'], 'response': t, 'pred': boxed_letter(t, 'A-J')}
                      for i, (t, r) in enumerate(zip(texts, ds))])
    if record_path:
        with open(record_path, 'w') as f:
            json.dump({'correct': rec}, f)
    return {'acc': sum(rec) / len(rec), 'n': len(rec)}


def run_gpqa(model, tok, n=198, record_path=None, gens_path=None):
    from datasets import load_dataset
    ds = load_dataset('Idavidrein/gpqa', 'gpqa_diamond', split='train').select(range(n))
    rng = random.Random(0)
    qs, gold = [], []
    for r in ds:
        opts = [r['Correct Answer'], r['Incorrect Answer 1'], r['Incorrect Answer 2'],
                r['Incorrect Answer 3']]
        order = rng.sample(range(4), 4)
        gold.append('ABCD'[order.index(0)])
        body = '\n'.join(f'{c}. {opts[i].strip()}' for c, i in zip('ABCD', order))
        qs.append(f"{r['Question']}\n\nOptions:\n{body}\n\nPlease reason step by "
                  "step, and give your final answer as a single letter within \\boxed{}.")
    texts = generate(model, tok, qs)
    rec = [int(boxed_letter(t, 'A-D') == g) for t, g in zip(texts, gold)]
    _dump(gens_path, [{'i': i, 'question': q, 'gold': g, 'response': t, 'pred': boxed_letter(t, 'A-D')}
                      for i, (q, t, g) in enumerate(zip(qs, texts, gold))])
    if record_path:
        with open(record_path, 'w') as f:
            json.dump({'correct': rec}, f)
    return {'acc': sum(rec) / len(rec), 'n': len(rec)}


def main(model_path, tag, smoke=False, only=None, force=False):
    from run_downstream import load, TEACHER
    os.environ['MODEL'] = TEACHER
    sm = '.smoke' if smoke else ''
    out_path = os.path.join(OUT, f'{tag}.gen{sm}.json')
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}
    results['model_path'] = str(model_path)
    model, tok = load(model_path)

    def save():
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=1)
    want = lambda t: (only is None or t in only.replace('+', ',').split(',')) and (force or t not in results)
    rp = lambda t: None if smoke else os.path.join(OUT, f'{tag}.{t}.percq.json')
    gp = lambda t: None if smoke else os.path.join(OUT, f'{tag}.{t}.gens.jsonl')
    if want('math500'):
        results['math500'] = run_math500(model, tok, n=8 if smoke else None,
                                         k=2 if smoke else MATH_K, record_path=rp('math500'), gens_path=gp('math500'))
        print('math500:', results['math500'], flush=True); save()
    if want('mmlu_pro'):
        results['mmlu_pro'] = run_mmlu_pro(model, tok, n=8 if smoke else 500, record_path=rp('mmlu_pro'), gens_path=gp('mmlu_pro'))
        print('mmlu_pro:', results['mmlu_pro'], flush=True); save()
    if want('gpqa_diamond'):
        results['gpqa_diamond'] = run_gpqa(model, tok, n=8 if smoke else 198, record_path=rp('gpqa'), gens_path=gp('gpqa'))
        print('gpqa_diamond:', results['gpqa_diamond'], flush=True); save()
    print(f'saved {out_path}', flush=True)


if __name__ == '__main__':
    fire.Fire(main)
