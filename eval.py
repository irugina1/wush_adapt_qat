import json
import os
import random
import re

import fire
import pandas as pd
import torch
import wandb
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import preprocessing
from llmfoundry_utils import dtype_from_str

WANDB_ENTITY = os.environ.get('WANDB_ENTITY', None)
WANDB_PROJECT = os.environ.get('WANDB_PROJECT', None)


def batch_eval(model, tokenizer, dataset_name, batch, collect_raw=False):
    preprocess_fn = getattr(preprocessing, f'{dataset_name}_preprocessing_function')
    chat_text = [preprocess_fn({'input': inp, 'output': ''})['prompt'] for inp in batch]

    model_inputs = tokenizer(chat_text, return_tensors="pt", padding=True).to("cuda")
    generated_ids = model.generate(
        **model_inputs,
        max_length=512, do_sample=False, num_beams=1, top_p=None, temperature=None,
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


@torch.no_grad()
def eval(model, tokenizer, dataset_name, subsample=None, batch_size=8, collect_raw=False):
    """Returns ({'acc_original': float, 'acc_lenient': float}, raw_texts, per-sample
    dicts with both verdicts, labels). 'original' is HALO's scoring, 'lenient' the
    current one — see is_correct_original / is_correct_lenient."""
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
    else:
        assert False, f"Unknown dataset {dataset_name}"

    if subsample is not None:
        assert type(subsample) == int, "subsample must be an integer"
        assert subsample <= len(dataset), "subsample must be less than the dataset size"
        assert subsample > 0, "subsample must be greater than 0"
        # Seeded RNG so the subset is reproducible across runs.
        rng = random.Random(42)
        dataset = dataset.select(rng.sample(range(len(dataset)), subsample))

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    results = []
    results_raw = []
    labels_all = []
    for batch in tqdm(dataloader):
        preds, preds_raw = batch_eval(model, tokenizer, dataset_name, batch['inp'], collect_raw=collect_raw)
        labels = batch['label']
        results.extend([
            {'correct_original': is_correct_original(pred, label, dataset_name),
             'correct_lenient': is_correct_lenient(pred, label, dataset_name)}
            for pred, label in zip(preds, labels)
        ])
        results_raw.extend(preds_raw)
        labels_all.extend(labels)

    metrics = {
        'acc_original': sum(r['correct_original'] for r in results) / len(results),
        'acc_lenient': sum(r['correct_lenient'] for r in results) / len(results),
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

    model.eval()
    model.cuda()
    model.to(dtype=dtype)
    return model, tokenizer


def auto_batch_size():
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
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
):
    if batch_size == 'auto':
        batch_size = auto_batch_size()
        print(f'Auto batch size: {batch_size}')
    out_path = os.path.join(model_path, 'eval.txt')
    if os.path.exists(out_path) and not force:
        print('evaluation already exists, skipping evaluation...')
    else:
        print(f'Evaluating {model_path} on {dataset}...')
        model, tokenizer = load_model(model_path, precision)
        acc, results_raw, results, labels = eval(
            model, tokenizer, dataset, subsample=subsample, batch_size=batch_size,
            collect_raw=write_out)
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

    if WANDB_PROJECT is not None:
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
    print('Done!')


if __name__ == '__main__':
    fire.Fire(main)
