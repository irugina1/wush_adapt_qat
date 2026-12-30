"""Downstream benchmarks for the QAD final checkpoints (and the FP teacher).

Two tiers per model:
  1. lm-eval loglikelihood suite: mmlu, arc_challenge, hellaswag, winogrande
     (0-shot, full test sets) — cheap capability-retention probes.
  2. Generative GSM8K with the chat template and thinking enabled: fixed
     300-question subset of the test split, Qwen-recommended sampling
     (temp 0.6, top_p 0.95, top_k 20), 4096 new tokens, answer = \\boxed{...}
     or the last number after </think>. The repo's eval.py GSM8K harness
     (512-token greedy) cannot host the thinking model's <think> blocks.

Usage: python run_downstream.py --model_path=<ckpt dir or 'teacher'> --tag=<name>
Writes <OUT>/<tag>.json.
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

TEACHER = os.environ.get('QAD_TEACHER', 'Qwen/Qwen3-4B-Thinking-2507')  # or --base_model
LL_TASKS = ['mmlu', 'arc_challenge', 'hellaswag', 'winogrande']
GSM8K_N = 300
GSM8K_MAX_NEW = 4096
GSM8K_BS = 32


def load(model_path):
    if model_path == 'teacher':
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from llmfoundry_utils import dtype_from_str
        model = AutoModelForCausalLM.from_pretrained(
            TEACHER, torch_dtype=dtype_from_str('bfloat16'), trust_remote_code=True,
            attn_implementation='sdpa').cuda().eval()
        tok = AutoTokenizer.from_pretrained(TEACHER, trust_remote_code=True)
        return model, tok
    from eval import load_model
    model, tok = load_model(model_path, 'bfloat16')
    model.eval()
    return model, tok


def run_lm_eval(model, tok, limit=None):
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=16)
    res = lm_eval.simple_evaluate(model=lm, tasks=LL_TASKS, limit=limit)
    out = {}
    for task in LL_TASKS:
        r = res['results'][task]
        acc = r.get('acc_norm,none', r.get('acc,none'))
        out[task] = {'acc': r.get('acc,none'), 'acc_norm': r.get('acc_norm,none'),
                     'headline': acc}
        print(f'{task:15s} acc={r.get("acc,none")} acc_norm={r.get("acc_norm,none")}', flush=True)
    return out


def extract_answer(text):
    """Final answer from a thinking response: strip the think block, then
    \\boxed{...} if present, else the last number."""
    if '</think>' in text:
        text = text.split('</think>')[-1]
    # one-level-nested-tolerant, same regex as run_gen_evals.boxed — the flat
    # [^{}]* form misses \boxed{\frac{72}{1}} and falls through to the body
    m = re.findall(r'\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}', text)
    if m:
        # first number inside the box (the trailing ones are denominators/units)
        nums = re.findall(r'-?\d+(?:\.\d+)?', m[-1].replace(',', ''))
        return nums[0] if nums else None
    nums = re.findall(r'-?\d+(?:\.\d+)?', text.replace(',', ''))
    return nums[-1] if nums else None


def norm_num(s):
    try:
        f = float(s)
        if f != f or f in (float('inf'), float('-inf')):
            return None
        return int(f) if f == int(f) else f
    except (TypeError, ValueError):
        return None


@torch.no_grad()
def run_gsm8k(model, tok, n=GSM8K_N, seed=0, record_path=None):
    from datasets import load_dataset
    ds = load_dataset('gsm8k', 'main', split='test').shuffle(seed=0).select(range(n))
    tok.padding_side = 'left'
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    torch.manual_seed(seed)
    records = []
    correct, done = 0, 0
    for start in range(0, n, GSM8K_BS):
        rows = ds.select(range(start, min(start + GSM8K_BS, n)))
        prompts = [tok.apply_chat_template(
            [{'role': 'user', 'content': q + '\nPlease reason step by step, and put your '
                                              'final answer within \\boxed{}.'}],
            tokenize=False, add_generation_prompt=True) for q in rows['question']]
        inputs = tok(prompts, return_tensors='pt', padding=True).to('cuda')
        gen = model.generate(**inputs, max_new_tokens=GSM8K_MAX_NEW, do_sample=True,
                             temperature=0.6, top_p=0.95, top_k=20, use_cache=True,
                             pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, inputs['input_ids'].shape[1]:], skip_special_tokens=False)
        for text, gold in zip(texts, rows['answer']):
            pred = norm_num(extract_answer(text))
            ref = norm_num(gold.split('####')[-1].strip().replace(',', ''))
            ok = int(pred is not None and pred == ref)
            records.append(ok)
            correct += ok
            done += 1
        print(f'gsm8k {done}/{n}: acc so far {correct/done:.3f}', flush=True)
    if record_path:
        with open(record_path, 'w') as f:
            json.dump({'seed': seed, 'n': n, 'correct': records}, f)
    return {'acc': correct / n, 'n': n, 'seed': seed}


def main(model_path, tag, smoke=False, gsm8k_full_only=False, gsm8k_seed=0,
         base_model=None):
    global TEACHER
    if base_model:
        TEACHER = base_model
    os.environ['MODEL'] = TEACHER
    os.makedirs(OUT, exist_ok=True)
    out_path = os.path.join(OUT, f'{tag}.json')
    if gsm8k_full_only:
        # tighten GSM8K to the full 1319-question test set (se ~ +-0.8 pts),
        # optionally at a nonzero decoding seed. Writes ONLY the per-question
        # record file (so concurrent seeds of one tag never share a file —
        # merging into {tag}.json here lost seed keys to a write race);
        # make_tables.py computes the accuracies from the records.
        model, tok = load(model_path)
        rec = os.path.join(OUT, f'{tag}.gsm8k_s{gsm8k_seed}.percq.json')
        r = run_gsm8k(model, tok, n=1319, seed=gsm8k_seed, record_path=rec)
        print(f'{tag} gsm8k full s{gsm8k_seed}: {r} -> {rec}', flush=True)
        return
    model, tok = load(model_path)
    results = {'model_path': model_path}
    results['loglikelihood'] = run_lm_eval(model, tok, limit=20 if smoke else None)
    results['gsm8k_thinking'] = run_gsm8k(model, tok, n=8 if smoke else GSM8K_N)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=1)
    print(f'saved {tag}.json', flush=True)


if __name__ == '__main__':
    fire.Fire(main)
