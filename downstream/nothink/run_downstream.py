"""Downstream benchmarks for the Llama-3.1-8B-Instruct QAD final checkpoints
(and the bf16 teacher). Non-thinking model, so unlike the Qwen harness
(downstream/thinking/run_downstream.py) GSM8K is strict-match:

  1. lm-eval loglikelihood suite: mmlu, arc_challenge, hellaswag, winogrande
     (0-shot, full test sets) — same tier as the Qwen arm.
  2. Generative GSM8K, chat template, GREEDY, 512 new tokens, full 1319-question
     test set, 0-shot with the Llama-3 eval prompt ("... end with 'The final
     answer is [answer]'"). Headline = strict match on that phrase; a flexible
     score (last number in the response) is recorded too. The accuracy on the
     Qwen arm's fixed 300-question subset (shuffle(seed=0)[:300]) is derived
     from the same generations for cross-model comparison.

Usage: python run_downstream.py --model_path=<ckpt dir or 'teacher'> --tag=<name> [--smoke]
Writes <OUT>/<tag>.json and <OUT>/<tag>.gsm8k_s0.percq.json (per-question record).
"""
import json
import os
import re
import sys

import fire
import torch

# QAD_TEACHER / QAD_NO_THINK=1 re-target this harness at another model
# (e.g. Qwen/Qwen3-32B, non-thinking).
# Repo root comes from this file's location; results go to QAD_DOWNSTREAM_OUT
# (default: <repo>/results/downstream/nothink).
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
OUT = os.environ.get('QAD_DOWNSTREAM_OUT') or os.path.join(_ROOT, 'results', 'downstream', 'nothink')
sys.path.insert(0, _ROOT)   # eval.py
sys.path.insert(0, _HERE)   # run_downstream
os.makedirs(OUT, exist_ok=True)

TEACHER = os.environ.get('QAD_TEACHER', 'meta-llama/Llama-3.1-8B-Instruct')


def no_think(tok):
    """QAD_NO_THINK=1: make every apply_chat_template call on this tokenizer render
    in non-thinking mode (enable_thinking=False) when the template supports the
    flag — hybrid Qwen3 models default to thinking, which would put <think> blocks
    in every generative eval (ours and lm-eval's chat-template tasks)."""
    if os.environ.get('QAD_NO_THINK') == '1' and 'enable_thinking' in (getattr(tok, 'chat_template', None) or ''):
        orig = tok.apply_chat_template

        def wrapped(*a, **kw):
            kw.setdefault('enable_thinking', False)
            return orig(*a, **kw)
        tok.apply_chat_template = wrapped
    return tok
LL_TASKS = ['mmlu', 'arc_challenge', 'hellaswag', 'winogrande']
GSM8K_N_FULL = 1319
GSM8K_SUBSET_N = 300
GSM8K_MAX_NEW = 512
GSM8K_BS = 64
GSM8K_PROMPT = ('Given the following problem, reason and give a final answer to the problem.\n'
                'Problem: {q}\n'
                'Your response should end with "The final answer is [answer]" where [answer] '
                'is the response to the problem.')


def load(model_path):
    if model_path == 'teacher':
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from llmfoundry_utils import dtype_from_str
        model = AutoModelForCausalLM.from_pretrained(
            TEACHER, torch_dtype=dtype_from_str('bfloat16'), attn_implementation='sdpa').cuda().eval()
        tok = AutoTokenizer.from_pretrained(TEACHER)
        return model, no_think(tok)
    from eval import load_model
    model, tok = load_model(model_path, 'bfloat16')
    model.eval()
    if os.environ.get('QAD_NO_QW_CACHE') == '1':
        # eval mode caches each layer's quantized weight, i.e. a second copy of the
        # model; a 32B student plus that copy does not fit one 94 GB H100. Off =
        # requantize per forward, same numerics (as eval_kl.py does).
        for m in model.modules():
            if hasattr(m, '_qwH_cache_enabled'):
                m._qwH_cache_enabled = False
                m._frozen_qwH_cache = None
    return model, no_think(tok)


def run_lm_eval(model, tok, limit=None):
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=16)
    res = lm_eval.simple_evaluate(model=lm, tasks=LL_TASKS, limit=limit, log_samples=bool(os.environ.get('QAD_TAG')))
    if os.environ.get('QAD_TAG') and not limit:
        # per-question correctness for paired tests: <tag>.<task>.percq.json = [0/1 ...] in doc order
        for task, samples in res.get('samples', {}).items():
            key = 'acc_norm' if task in ('arc_challenge', 'hellaswag') else 'acc'
            vals = [int(round(smp.get(key, smp.get('acc', 0)))) for smp in sorted(samples, key=lambda x: (x.get('doc_id', 0)))]
            with open(os.path.join(OUT, f"{os.environ['QAD_TAG']}.{task}.percq.json"), 'w') as f:
                json.dump({'correct': vals, 'metric': key}, f)
    out = {}
    for task in LL_TASKS:
        r = res['results'][task]
        acc = r.get('acc_norm,none', r.get('acc,none'))
        out[task] = {'acc': r.get('acc,none'), 'acc_norm': r.get('acc_norm,none'),
                     'headline': acc}
        print(f'{task:15s} acc={r.get("acc,none")} acc_norm={r.get("acc_norm,none")}', flush=True)
    return out


def norm_num(s):
    try:
        f = float(s)
        if f != f or f in (float('inf'), float('-inf')):
            return None
        return int(f) if f == int(f) else f
    except (TypeError, ValueError):
        return None


NUM = r'-?\$?\d[\d,]*(?:\.\d+)?'


def extract_strict(text):
    m = re.findall(r'[Tt]he final answer is:?\s*\**\s*\$?\s*(' + NUM + ')', text)
    return m[-1].replace('$', '').replace(',', '') if m else None


def extract_flex(text):
    m = re.findall(NUM, text)
    return m[-1].replace('$', '').replace(',', '') if m else None


@torch.no_grad()
def run_gsm8k(model, tok, n=GSM8K_N_FULL, seed=0, record_path=None):
    from datasets import load_dataset
    ds = load_dataset('gsm8k', 'main', split='test')
    # the Qwen arm's fixed subset: indices of shuffle(seed=0)[:300] in test order
    sub_idx = set(ds.shuffle(seed=0).select(range(GSM8K_SUBSET_N))['question'])
    ds = ds.select(range(n))
    tok.padding_side = 'left'
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    torch.manual_seed(seed)
    strict, flex, in_sub = [], [], []
    for start in range(0, n, GSM8K_BS):
        rows = ds.select(range(start, min(start + GSM8K_BS, n)))
        prompts = [tok.apply_chat_template([{'role': 'user', 'content': GSM8K_PROMPT.format(q=q)}],
                                           tokenize=False, add_generation_prompt=True)
                   for q in rows['question']]
        inputs = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
        gen = model.generate(**inputs, max_new_tokens=GSM8K_MAX_NEW, do_sample=False,
                             use_cache=True, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        for text, q, gold in zip(texts, rows['question'], rows['answer']):
            ref = norm_num(gold.split('####')[-1].strip().replace(',', ''))
            ps, pf = norm_num(extract_strict(text)), norm_num(extract_flex(text))
            strict.append(int(ps is not None and ps == ref))
            flex.append(int(pf is not None and pf == ref))
            in_sub.append(int(q in sub_idx))
        print(f'gsm8k {len(strict)}/{n}: strict {sum(strict)/len(strict):.3f} '
              f'flex {sum(flex)/len(flex):.3f}', flush=True)
    if record_path:
        with open(record_path, 'w') as f:
            json.dump({'seed': seed, 'n': n, 'correct': strict, 'correct_flex': flex,
                       'in_subset300': in_sub}, f)
    sub = [s for s, m in zip(strict, in_sub) if m]
    return {'acc': sum(strict) / n, 'acc_flex': sum(flex) / n, 'n': n,
            'acc_subset300': (sum(sub) / len(sub)) if sub else None, 'n_subset300': len(sub),
            'decoding': 'greedy', 'max_new_tokens': GSM8K_MAX_NEW}


def main(model_path, tag, smoke=False):
    os.environ['MODEL'] = TEACHER
    os.makedirs(OUT, exist_ok=True)
    out_path = os.path.join(OUT, f'{tag}.json')
    model, tok = load(model_path)
    os.environ['QAD_TAG'] = tag
    results = {'model_path': model_path}
    results['loglikelihood'] = run_lm_eval(model, tok, limit=20 if smoke else None)
    rec = None if smoke else os.path.join(OUT, f'{tag}.gsm8k_s0.percq.json')
    results['gsm8k_strict'] = run_gsm8k(model, tok, n=16 if smoke else GSM8K_N_FULL, record_path=rec)
    if smoke:
        out_path = os.path.join(OUT, f'{tag}.smoke.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=1)
    print(f'saved {out_path}', flush=True)


if __name__ == '__main__':
    fire.Fire(main)
