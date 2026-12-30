"""Extra lm-eval tasks for the Llama QAD finals (+ teacher), beyond the four
in run_downstream.py:

  QUASAR-table parity (paper Table 2 evaluates Llama-3.1-8B-Instruct on eight
  benchmarks; our teacher matches theirs to the decimal on MMLU/ARC-C/
  HellaSwag/WinoGrande, so the same lm-eval protocol is assumed):
    arc_easy (acc_norm), truthfulqa_mc2 (acc), ifeval (prompt/inst x
    strict/loose, chat template), gsm8k = lm-eval's 5-shot raw-prompt
    strict-match (the protocol under which their teacher scores 70.1).
  Generation-heavy adds for a non-thinking instruct model:
    gsm8k_cot_llama (Meta's 8-shot CoT protocol, chat template, multiturn
    fewshots), bbh_cot_fewshot (3-shot CoT, 27 subtasks, exact match),
    humaneval_instruct (pass@1, greedy, executes generated code).

Usage: python run_lm_extras.py --model_path=<ckpt dir or 'teacher'> --tag=<name> [--smoke]
Writes <OUT>/<tag>.extras.json (merged into an existing one).
"""
import inspect
import json
import os
import sys

import fire

# Repo root comes from this file's location; results go to QAD_DOWNSTREAM_OUT
# (default: <repo>/results/downstream/nothink).
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
OUT = os.environ.get('QAD_DOWNSTREAM_OUT') or os.path.join(_ROOT, 'results', 'downstream', 'nothink')
sys.path.insert(0, _ROOT)   # eval.py
sys.path.insert(0, _HERE)   # run_downstream
os.makedirs(OUT, exist_ok=True)

RAW_TASKS = ['arc_easy', 'truthfulqa_mc2', 'gsm8k', 'bbh_cot_fewshot']
CHAT_TASKS = ['ifeval', 'gsm8k_cot_llama', 'humaneval_instruct']
KEEP = {  # task -> metrics to record (lm-eval key without the ',none' suffix)
    'arc_easy': ['acc', 'acc_norm'], 'truthfulqa_mc2': ['acc'],
    'gsm8k': ['exact_match,strict-match', 'exact_match,flexible-extract'],
    'gsm8k_cot_llama': ['exact_match,strict-match', 'exact_match,flexible-extract'],
    'ifeval': ['prompt_level_strict_acc', 'inst_level_strict_acc', 'prompt_level_loose_acc',
               'inst_level_loose_acc'],
    'bbh_cot_fewshot': ['exact_match,get-answer'],
    'humaneval_instruct': ['pass@1,create_test'],
}


def pick(r, keys):
    out = {}
    for k in keys:
        for cand in (k, k + ',none'):
            if cand in r:
                out[k] = r[cand]
                break
    return out


SAVE_SAMPLES = ('gsm8k', 'gsm8k_cot_llama', 'ifeval', 'humaneval_instruct', 'bbh_cot_fewshot_')


def run(model, tok, tasks, chat, limit, tag=None):
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    os.environ['HF_ALLOW_CODE_EVAL'] = '1'
    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=16, max_length=4096)
    sig = inspect.signature(lm_eval.simple_evaluate).parameters
    kw = {}
    if chat:
        kw['apply_chat_template'] = True
        kw['fewshot_as_multiturn'] = True
    if 'confirm_run_unsafe_code' in sig:
        kw['confirm_run_unsafe_code'] = True
    # LMEVAL_MAX_GEN_TOKS overrides the tasks' generation cap (lm-eval's HF default is 256,
    # which truncates ~10 % of Qwen3-32B's CoT answers); results are then stored under
    # <task><LMEVAL_TASK_SUFFIX> so the default-cap numbers are kept alongside.
    if os.environ.get('LMEVAL_MAX_GEN_TOKS'):
        kw['gen_kwargs'] = f"max_gen_toks={int(os.environ['LMEVAL_MAX_GEN_TOKS'])}"
    suffix = os.environ.get('LMEVAL_TASK_SUFFIX', '')
    full = lm_eval.simple_evaluate(model=lm, tasks=tasks, limit=limit, log_samples=True, **kw)
    res = full['results']
    if tag and not limit:
        for k, samples in full.get('samples', {}).items():
            if k in SAVE_SAMPLES or k.startswith(SAVE_SAMPLES[-1]):
                with open(os.path.join(OUT, f'{tag}.{k}{suffix}.samples.jsonl'), 'w') as f:
                    for smp in samples:
                        f.write(json.dumps({'doc_id': smp['doc_id'], 'target': smp.get('target'),
                                            'response': smp['resps'][0][0] if smp.get('resps') else None,
                                            'filtered': smp.get('filtered_resps'), 'filter': smp.get('filter'),
                                            **{m: smp[m] for m in smp if m in ('exact_match', 'pass@1', 'prompt_level_strict_acc', 'inst_level_strict_acc', 'prompt_level_loose_acc', 'inst_level_loose_acc')}}) + '\n')
    if tag and not limit:
        # per-question records for the log-likelihood extras, in doc order, for the
        # downstream bootstrap (same format as run_downstream's <tag>.<task>.percq.json).
        # arc_easy: 0/1 under acc_norm (the metric make_avg_table.py reads);
        # truthfulqa_mc2: the per-question mc2 score, a probability in [0, 1].
        for k, key in (('arc_easy', 'acc_norm'), ('truthfulqa_mc2', 'acc')):
            samples = full.get('samples', {}).get(k)
            if samples:
                vals = [float(smp[key]) for smp in sorted(samples, key=lambda x: x.get('doc_id', 0))]
                with open(os.path.join(OUT, f'{tag}.{k}{suffix}.percq.json'), 'w') as f:
                    json.dump({'correct': vals, 'metric': key}, f)
    out = {}
    for t in tasks:
        out[t + suffix] = pick(res[t], KEEP[t])
        out[t + suffix]['chat_template'] = chat
        if suffix:
            out[t + suffix]['max_gen_toks'] = int(os.environ['LMEVAL_MAX_GEN_TOKS'])
        print(f'{t + suffix:20s} {out[t + suffix]}', flush=True)
        if t == 'bbh_cot_fewshot':  # keep the per-subtask numbers too
            out['bbh_subtasks'] = {k: v.get('exact_match,get-answer') for k, v in res.items()
                                   if k.startswith('bbh_cot_fewshot_')}
    return out


def main(model_path, tag, smoke=False, only=None, force=False):
    from run_downstream import load, TEACHER
    os.environ['MODEL'] = TEACHER
    out_path = os.path.join(OUT, f'{tag}.extras' + ('.smoke' if smoke else '') + '.json')
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}
    results['model_path'] = str(model_path)
    model, tok = load(model_path)
    limit = 8 if smoke else None
    groups = [(RAW_TASKS, False), (CHAT_TASKS, True)]
    for tasks, chat in groups:
        sfx = os.environ.get('LMEVAL_TASK_SUFFIX', '')
        tasks = [t for t in tasks if (only is None or t in only.replace('+', ',').split(',')) and (force or (t + sfx) not in results)]
        if not tasks:
            continue
        results.update(run(model, tok, tasks, chat, limit, tag=tag))
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=1)
    print(f'saved {out_path}', flush=True)


if __name__ == '__main__':
    fire.Fire(main)
