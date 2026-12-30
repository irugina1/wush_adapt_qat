"""One-time: filter mlabonne/open-perfectblend to rows that have both a human
and a gpt turn (a handful of prompt-only rows crash the llmfoundry map, which
has no skip path in 0.8.0), and save as parquet for load_dataset(<dir>)."""
import os
from datasets import load_dataset

d = load_dataset('mlabonne/open-perfectblend', split='train')
n0 = len(d)
d = d.filter(
    lambda x: any(t['from'] == 'human' for t in x['conversations'])
    and any(t['from'] == 'gpt' for t in x['conversations']),
    num_proc=6)
print(f'kept {len(d)}/{n0} rows ({n0 - len(d)} dropped)')
out = os.path.expanduser('~/walo_artifacts/data/openpb_clean')
os.makedirs(out, exist_ok=True)
d.to_parquet(os.path.join(out, 'train.parquet'))
print('wrote', out)
