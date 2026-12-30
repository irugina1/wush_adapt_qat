"""One-time: build an SFT subset of nvidia/OpenMathReasoning (QUADAR-style
adaptation data: a base model learns instruction following and long-form math
reasoning from R1 CoT traces via plain CE).

From the `cot` split this keeps answer-extracted problems, deduplicates by
problem statement (the split holds ~3.2M solutions over far fewer problems),
drops rows whose tokenized length exceeds the training max_seq_len (a
truncated trace loses its final \\boxed answer), and saves a fixed-size random
subset as parquet for load_dataset(<dir>).

  python omr_prepare.py --max_tokens 8192 --n_train 25000 \\
      --out ~/walo_artifacts/data/omr_25k_8k

Length filtering tokenizes problem + solution and adds a fixed margin for the
chat template wrapper (~30 tokens for Qwen3 ChatML; 96 is safely above it)
instead of rendering the template per row."""
import argparse
import os

from datasets import load_dataset
from transformers import AutoTokenizer

TEMPLATE_MARGIN = 96

parser = argparse.ArgumentParser()
parser.add_argument('--model', default='Qwen/Qwen3-4B-Base')
parser.add_argument('--max_tokens', type=int, default=8192)
parser.add_argument('--n_train', type=int, default=25000)
parser.add_argument('--out', required=True)
parser.add_argument('--seed', type=int, default=17)
parser.add_argument('--num_proc', type=int, default=16)
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.model)

d = load_dataset('nvidia/OpenMathReasoning', split='cot')
n0 = len(d)
d = d.filter(lambda x: x['problem_type'] == 'has_answer_extracted',
             num_proc=args.num_proc)
print(f'answer-extracted: kept {len(d)}/{n0} rows')

# Work on a shuffled slab a few times the target size: tokenizing all 3M rows
# would take hours for a subset that needs ~2x the target to survive the
# length filter and dedup.
slab = min(len(d), max(6 * args.n_train, 150_000))
d = d.shuffle(seed=args.seed).select(range(slab))

d = d.map(
    lambda x: {'n_tokens': len(tokenizer(x['problem'] + x['generated_solution'])['input_ids'])
               + TEMPLATE_MARGIN},
    num_proc=args.num_proc)
d = d.filter(lambda x: x['n_tokens'] <= args.max_tokens, num_proc=args.num_proc)
print(f'length <= {args.max_tokens}: kept {len(d)}/{slab} of the slab')

# Dedup by problem, keeping the first (post-shuffle: a random) solution.
seen = set()
keep = []
for i, p in enumerate(d['problem']):
    if p not in seen:
        seen.add(p)
        keep.append(i)
d = d.select(keep)
print(f'dedup by problem: kept {len(d)}')

assert len(d) >= args.n_train, \
    f'only {len(d)} rows survived; lower --n_train or raise the slab factor'
d = d.select(range(args.n_train))
d = d.select_columns(['problem', 'generated_solution', 'expected_answer', 'n_tokens'])

total = sum(d['n_tokens'])
print(f'final: {len(d)} rows, {total / 1e6:.0f}M tokens '
      f'(mean {total // len(d)}, max {max(d["n_tokens"])})')

out = os.path.expanduser(args.out)
os.makedirs(out, exist_ok=True)
d.to_parquet(os.path.join(out, 'train.parquet'))
print('wrote', out)
