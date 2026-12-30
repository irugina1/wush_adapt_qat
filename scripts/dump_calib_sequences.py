"""Replay a finished run's fixed-WUSH calibration draw and dump the sequences.

train._calibrate_fixed_wush draws the first ceil(calib_sequences / world_size)
sequences of each rank's first-epoch loader shard. This rebuilds that loader
(same yaml overlay, tokenizer, seed, world size and device batch size), walks
every rank's DistributedSampler shard on the CPU with the same microbatch
slicing / length-sorted re-bucketing, and writes one row per sequence
(rank, draw position, dataset index, real-token input_ids). With --log it
checks each rank's (sequences, real tokens, padded positions, microbatches)
against the training log's 'Calibrating fixed WUSH transforms ...' lines.

Preprocessing reads MODEL (and QLLMT_ENABLE_THINKING) from the environment,
exactly as in the training job; --model sets MODEL.

  python scripts/dump_calib_sequences.py --model Qwen/Qwen3-4B-Base --dataset omr \
      --hf_name $HOME/walo_artifacts/data/omr_100k_18k --max_seq_len 18432 \
      --global_bs 16 --micro_bs 1 --world_size 8 --seed 1 \
      --calib_sequences 2048 --calib_mbs 32 --calib_length_sort \
      --log logs/omr_full_1738499_9.out --log logs/omr_full_1745685_9.out --out /path/to/outdir
"""

import argparse
import collections
import json
import os
import re
import sys

# Build the dataset as a single process: llm-foundry's non-zero local ranks
# wait on a signal file and composer's barrier refuses WORLD_SIZE>1 without a
# process group. The per-rank shards are rebuilt below with explicit ranks.
for k, v in {'WORLD_SIZE': '1', 'RANK': '0', 'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '1', 'NODE_RANK': '0'}.items():
    os.environ[k] = v

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--dataset', required=True, help='configs/fft_<dataset>.yaml overlay')
    p.add_argument('--hf_name', required=True)
    p.add_argument('--max_seq_len', type=int, default=None, help='MAX_SEQ_LEN override (unset = the overlay default)')
    p.add_argument('--global_bs', type=int, required=True)
    p.add_argument('--micro_bs', type=int, required=True)
    p.add_argument('--world_size', type=int, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--calib_sequences', type=int, required=True)
    p.add_argument('--calib_mbs', type=int, default=None)
    p.add_argument('--calib_length_sort', action='store_true')
    p.add_argument('--log', action='append', default=[],
                   help='training log to verify the per-rank counts against (repeatable: runs sharing a draw)')
    p.add_argument('--out', required=True)
    args = p.parse_args()
    os.environ['MODEL'] = args.model

    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from omegaconf import OmegaConf as om

    from dataloader_utils import build_dataloader
    from train import (_iter_microbatches, _move_batch_to_device, _rebatch_by_length, _slice_batch,
                       build_tokenizer)

    overrides = [f'model_name_or_path={args.model}', f'train_loader.dataset.hf_name={args.hf_name}']
    if args.max_seq_len:
        overrides.append(f'max_seq_len={args.max_seq_len}')
    cfg = om.merge(om.load(os.path.join(REPO, 'configs/base.yaml')),
                   om.load(os.path.join(REPO, f'configs/fft_{args.dataset}.yaml')),
                   om.from_dotlist(overrides))
    loader_cfg = om.create(om.to_container(cfg.train_loader, resolve=True))
    # in-process loading; worker count does not affect the sampler's order
    loader_cfg.num_workers = 0
    loader_cfg.persistent_workers = False
    loader_cfg.prefetch_factor = None
    tok_cfg = om.to_container(cfg.tokenizer, resolve=True)
    tokenizer = build_tokenizer(tok_cfg['name'], tok_cfg.get('kwargs', {}))

    device_bs = args.global_bs // args.world_size
    loader = build_dataloader(loader_cfg, tokenizer, device_bs, seed=args.seed)
    ds, collate = loader.dataset, loader.collate_fn
    print(f'dataset: {len(ds)} examples after preprocessing/filtering', flush=True)

    calib_mbs = max(1, args.calib_mbs or args.micro_bs)
    piece = min(calib_mbs, device_bs)
    merge = -(-calib_mbs // device_bs) if calib_mbs > device_bs else 1
    rank_sequences = -(-args.calib_sequences // args.world_size)
    cpu = torch.device('cpu')

    rows = collections.defaultdict(list)
    per_rank = []
    for rank in range(args.world_size):
        sampler = torch.utils.data.DistributedSampler(ds, num_replicas=args.world_size, rank=rank,
                                                      shuffle=bool(loader_cfg.dataset.shuffle),
                                                      seed=args.seed, drop_last=bool(loader_cfg.drop_last))
        sampler.set_epoch(0)
        order = list(sampler)
        micros, picked, n_seq = [], [], 0
        for b in range(0, len(order) - device_bs + 1, device_bs):  # DataLoader(drop_last=True)
            idx = order[b:b + device_bs]
            batch = _move_batch_to_device(collate([ds[i] for i in idx]), cpu)
            pos = 0
            for micro in _iter_microbatches(batch, piece):
                room = rank_sequences - n_seq
                if int(micro['input_ids'].shape[0]) > room:
                    micro = _slice_batch(micro, 0, room)
                size = int(micro['input_ids'].shape[0])
                micros.append(micro)
                picked += idx[pos:pos + size]
                pos += size
                n_seq += size
                if n_seq >= rank_sequences:
                    break
            if n_seq >= rank_sequences:
                break
        for m in micros:
            for i in range(int(m['input_ids'].shape[0])):
                ids = m['input_ids'][i][m['attention_mask'][i].bool()]
                rows['input_ids'].append(ids.to(torch.int32).tolist())
                rows['num_tokens'].append(int(ids.numel()))
        rows['rank'] += [rank] * n_seq
        rows['draw_position'] += list(range(n_seq))
        rows['dataset_index'] += picked
        fwd = _rebatch_by_length(micros, calib_mbs, tokenizer.pad_token_id) if (merge > 1 or args.calib_length_sort) else micros
        stat = (n_seq, int(sum(int(m['attention_mask'].sum()) for m in fwd)),
                int(sum(m['input_ids'].numel() for m in fwd)), len(fwd))
        per_rank.append(stat)
        print(f'rank {rank}: {stat[0]} sequences ({stat[1]} real tokens, {stat[2]} padded positions '
              f'in {stat[3]} microbatches)', flush=True)

    verified = None
    pat = re.compile(r'Calibrating fixed WUSH transforms on (\d+) training sequences on this rank '
                     r'\((\d+) real tokens, (\d+) padded positions in (\d+) microbatches\)')
    for log_path in args.log:
        logged = [tuple(map(int, m.groups())) for m in pat.finditer(open(log_path).read())]
        ok = sorted(logged) == sorted(per_rank)
        verified = ok if verified is None else (verified and ok)
        print(f'log check vs {log_path}: {"MATCH" if ok else "MISMATCH"}', flush=True)
        if not ok:
            print(f'  logged:   {sorted(logged)}\n  replayed: {sorted(per_rank)}', flush=True)

    os.makedirs(args.out, exist_ok=True)
    pq.write_table(pa.table({
        'rank': pa.array(rows['rank'], pa.int16()),
        'draw_position': pa.array(rows['draw_position'], pa.int32()),
        'dataset_index': pa.array(rows['dataset_index'], pa.int64()),
        'num_tokens': pa.array(rows['num_tokens'], pa.int32()),
        'input_ids': pa.array(rows['input_ids'], pa.list_(pa.int32())),
    }), os.path.join(args.out, 'calib_sequences.parquet'))
    info = {
        'num_sequences': len(rows['rank']),
        'num_real_tokens': sum(rows['num_tokens']),
        'per_rank': [dict(zip(('sequences', 'real_tokens', 'padded_positions', 'microbatches'), s)) for s in per_rank],
        'model': args.model,
        'QLLMT_ENABLE_THINKING': os.environ.get('QLLMT_ENABLE_THINKING', '0'),
        'data': args.hf_name,
        'dataset_examples_after_filtering': len(ds),
        'loader': {'overlay': f'configs/fft_{args.dataset}.yaml', 'split': loader_cfg.dataset.split,
                   'max_seq_len': loader_cfg.dataset.max_seq_len, 'seed': args.seed, 'epoch': 0,
                   'world_size': args.world_size, 'global_batch_size': args.global_bs,
                   'device_batch_size': device_bs},
        'calibration': {'calib_sequences': args.calib_sequences, 'per_rank': rank_sequences,
                        'calib_microbatch_size': calib_mbs, 'calib_length_sort': args.calib_length_sort},
        'verified_against_log': verified,
        'verified_logs': [os.path.basename(x) for x in args.log],
        'note': 'input_ids are the real (unpadded) tokens of each sequence; rows are ordered by '
                '(rank, draw_position), the order train.py drew them in. dataset_index indexes the '
                'preprocessed/filtered dataset, not the raw parquet rows.',
    }
    with open(os.path.join(args.out, 'calib_info.json'), 'w') as f:
        json.dump(info, f, indent=2)
    print(f'wrote {args.out}', flush=True)
    if verified is False:
        sys.exit(2)


if __name__ == '__main__':
    main()
