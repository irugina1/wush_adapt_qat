"""Offline FlatQuant calibration (qllmt/nn/flatquant.py) for a Llama/Qwen model.

Fits FlatQuant's transforms and clipping ratios block by block on the FP chain
(each block's inputs are the full-precision model's hidden states, its target
the FP block output), with the run's quantizer, and writes them in the
walo_transforms.pt sidecar format for train.py's quant_config.flatquant_path.

Calibration data follows the reference's wikitext2 procedure on in-domain
data: training rows (rendered exactly like training: thinking chat template)
are concatenated into one token stream, from which `--nsamples` random
contiguous `--seqlen`-token windows are drawn.

Blocks are independent given the FP chain, so under torchrun each rank
calibrates every WORLD_SIZE-th block and rank 0 merges the results:

  QLLMT_ENABLE_THINKING=1 torchrun --nproc_per_node=4 flatquant_calibrate.py \\
      --model Qwen/Qwen3-4B-Base --data <omr_100k_18k> --precision int3g128 --out fq.pt
"""
import argparse
import logging
import os
import random
import time

import torch
import torch.distributed as dist
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from qllmt.nn.flatquant import _block_out, calibrate_block, calibrate_block_clips, calibrate_block_seqs, qwen_block_groups
from qllmt.nn.walo_helpers import INT_GROUP_PRECISION_RE

log = logging.getLogger('flatquant_calibrate')


def build_windows(data, tokenizer, nsamples, seqlen, seed, max_rows):
    import preprocessing
    d = load_dataset(data, split='train')
    order = list(range(len(d)))
    random.Random(seed).shuffle(order)
    stream, rows = [], 0
    need = nsamples * seqlen * 4          # enough stream for well-spread windows
    for i in order[:max_rows]:
        r = preprocessing.omr_preprocessing_function(dict(d[i]))
        stream += tokenizer(r['prompt'], add_special_tokens=False)['input_ids']
        stream += tokenizer(r['response'], add_special_tokens=False)['input_ids']
        rows += 1
        if len(stream) >= need:
            break
    rng = random.Random(seed)
    starts = [rng.randint(0, len(stream) - seqlen - 1) for _ in range(nsamples)]
    ids = torch.tensor([stream[s:s + seqlen] for s in starts], dtype=torch.long)
    return ids, rows, len(stream)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Qwen/Qwen3-4B-Base')
    ap.add_argument('--data', default=None, help='training dataset (window mode; not needed with --seq_dir)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--precision', default='int3g128')
    ap.add_argument('--weight_only', action='store_true')
    ap.add_argument('--fixed_transforms', default=None,
                    help='walo_transforms.pt of a fixed-WUSH (TWIST) run: keep its T_x/T_w and learn '
                         'only FlatQuant-style clipping ratios (for the _clip kernels)')
    ap.add_argument('--no_clip', action='store_true',
                    help='transform-only ablation: no learned clipping (ratios fixed at 1)')
    ap.add_argument('--nsamples', type=int, default=128)
    ap.add_argument('--seqlen', type=int, default=2048)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--bsz', type=int, default=4)
    ap.add_argument('--lr', type=float, default=5e-3)
    ap.add_argument('--diag_alpha', type=float, default=0.3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max_rows', type=int, default=5000)
    ap.add_argument('--layers', default=None, help='comma list of block indices (debug)')
    ap.add_argument('--seq_dir', default=None,
                    help="directory of rank<r>.pt sequence lists written by train.py's QLLMT_DUMP_CALIB_SEQS "
                         '(a TWIST run\'s exact calibration sequences): calibrate on those instead of windows '
                         '(no-clip only; block-sequential, data-parallel over sequences)')
    ap.add_argument('--n_eval', type=int, default=32, help='--seq_dir: sequences per rank for the reported MSEs')
    args = ap.parse_args()

    world = int(os.environ.get('WORLD_SIZE', 1))
    rank = int(os.environ.get('RANK', 0))
    local = int(os.environ.get('LOCAL_RANK', 0))
    logging.basicConfig(level=logging.INFO, format=f'[r{rank}] %(asctime)s %(name)s: %(message)s')
    if world > 1:
        dist.init_process_group('nccl')
    torch.cuda.set_device(local)
    dev = torch.device('cuda', local)
    os.environ.setdefault('MODEL', args.model)
    if os.environ.get('QLLMT_ENABLE_THINKING') != '1':
        raise SystemExit('set QLLMT_ENABLE_THINKING=1 (OMR rows render in thinking mode)')

    m = INT_GROUP_PRECISION_RE.fullmatch(args.precision)
    if not m:
        raise SystemExit(f'--precision must be int<B>g<N>, got {args.precision}')
    bits, group_size = int(m.group(1)), int(m.group(2))
    qmax = 2 ** (bits - 1) - 1

    t0 = time.time()
    if args.seq_dir:
        return main_seqs(args, world, rank, dev, bits, group_size, qmax, t0)
    if not args.data:
        raise SystemExit('--data is required (unless --seq_dir)')
    tok = AutoTokenizer.from_pretrained(args.model)
    ids, rows, stream_len = build_windows(args.data, tok, args.nsamples, args.seqlen, args.seed, args.max_rows)
    log.info(f'calibration windows: {tuple(ids.shape)} from {rows} rows ({stream_len} stream tokens)')

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(dev).eval()
    cfg = model.config
    layers = model.model.layers
    L = len(layers)
    mine = [l for l in range(L) if l % world == rank]
    if args.layers:
        sel = {int(x) for x in args.layers.split(',')}
        mine = [l for l in mine if l in sel]

    # FP chain: capture every assigned block's inputs (and one copy of the
    # other call arguments, identical for every batch of the same shape)
    inputs = {l: [] for l in mine}
    call_kwargs = {}

    def pre_hook(mod, a, kw, l):
        inputs[l].append(a[0].detach() if a else kw['hidden_states'].detach())
        if l not in call_kwargs:
            call_kwargs[l] = {k: v for k, v in kw.items()
                              if k not in ('hidden_states', 'past_key_value', 'past_key_values')}
    hooks = [layers[l].register_forward_pre_hook(lambda mod, a, kw, l=l: pre_hook(mod, a, kw, l),
                                                 with_kwargs=True) for l in mine]
    with torch.no_grad():
        for i in range(0, ids.shape[0], args.bsz):
            model(input_ids=ids[i:i + args.bsz].to(dev), use_cache=False, logits_to_keep=1)
    for h in hooks:
        h.remove()
    log.info(f'FP chain captured for blocks {mine} ({time.time() - t0:.0f}s)')

    fixed = None
    if args.fixed_transforms:
        if args.no_clip:
            raise SystemExit('--fixed_transforms learns clipping only; --no_clip would learn nothing')
        fixed = torch.load(args.fixed_transforms, map_location='cpu')
        fixed = {k: v for k, v in fixed.items() if not k.startswith('__')}
        log.info(f'fixed transforms for {len(fixed)} layers from {args.fixed_transforms}')
    head_dim = getattr(cfg, 'head_dim', None) or cfg.hidden_size // cfg.num_attention_heads
    result = {}
    for l in mine:
        tb = time.time()
        x = torch.cat(inputs.pop(l))
        kw = call_kwargs[l]
        kw['use_cache'] = False
        block = layers[l]
        if fixed is not None:
            pre = f'model.layers.{l}.'
            tr = {k[len(pre):]: (v['T_x'], v['T_w']) for k, v in fixed.items() if k.startswith(pre)}
            res = calibrate_block_clips(block, x, kw, transforms=tr, group_size=group_size, qmax=qmax,
                                        weight_only=args.weight_only, epochs=args.epochs,
                                        batch_size=args.bsz, lr=args.lr, log_prefix=f'block {l:2d}')
            for path, e in res.items():
                result[f'{pre}{path}'] = {'T_x': tr[path][0].float(), 'T_w': tr[path][1].float(), **e}
            del x
            log.info(f'block {l} clips calibrated in {time.time() - tb:.0f}s')
            continue
        groups = qwen_block_groups(block, cfg.num_attention_heads, head_dim)
        res = calibrate_block(block, x, kw, groups=groups, group_size=group_size, qmax=qmax,
                              weight_only=args.weight_only, epochs=args.epochs, batch_size=args.bsz,
                              lr=args.lr, diag_alpha=args.diag_alpha, seed=args.seed * 1000 + l,
                              learn_clip=not args.no_clip,
                              log_prefix=f'block {l:2d}')
        for path, e in res.items():
            result[f'model.layers.{l}.{path}'] = {f'fq_{k}': v for k, v in e.items()}
        del x
        log.info(f'block {l} calibrated in {time.time() - tb:.0f}s')

    part = f'{args.out}.part{rank}'
    torch.save(result, part)
    if world > 1:
        dist.barrier()
    if rank == 0:
        merged = {}
        for r in range(world):
            p = f'{args.out}.part{r}'
            merged.update(torch.load(p))
            os.remove(p)
        merged['__meta__'] = {k: v for k, v in vars(args).items()}
        merged['__meta__'].update(rows=rows, stream_tokens=stream_len, world=world)
        torch.save(merged, args.out)
        log.info(f'wrote {len(merged) - 1} layers to {args.out} ({time.time() - t0:.0f}s total)')
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def main_seqs(args, world, rank, dev, bits, group_size, qmax, t0):
    """Calibrate on a dumped sequence set. All ranks work on one block at a
    time, each on its shard of the sequences (balanced by length), and carry
    the FP chain forward block by block on the GPU. With --layers, the blocks
    before the first selected one only run forward (the FP chain), so disjoint
    block ranges can run as independent jobs and be merged afterwards."""
    import glob
    if not args.no_clip:
        raise SystemExit('--seq_dir supports the no-clip calibration only: pass --no_clip')
    if args.fixed_transforms:
        raise SystemExit('--seq_dir and --fixed_transforms are exclusive')
    files = sorted(glob.glob(os.path.join(args.seq_dir, 'rank*.pt')))
    if not files:
        raise SystemExit(f'no rank*.pt in {args.seq_dir}')
    # the dump writes rank0..rank{W-1}.pt: anything else is a stale or partial set
    want = [os.path.join(args.seq_dir, f'rank{r}.pt') for r in range(len(files))]
    if sorted(want) != files:
        raise SystemExit(f'{args.seq_dir} must hold exactly rank0..rank{len(files) - 1}.pt, found {files}')
    seqs = [s for f in files for s in torch.load(f)]
    if len(seqs) % world:
        raise SystemExit(f'{len(seqs)} sequences do not split evenly over {world} ranks')
    # snake-deal by length so every rank gets the same count and similar tokens
    by_len = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    mine_idx = [i for k, i in enumerate(by_len) if (k // world) % 2 == 0 and k % world == rank
                or (k // world) % 2 == 1 and world - 1 - k % world == rank]
    ntok = sum(len(s) for s in seqs)
    log.info(f'{len(seqs)} sequences ({ntok} tokens) from {len(files)} files; this rank: {len(mine_idx)} '
             f'sequences, {sum(len(seqs[i]) for i in mine_idx)} tokens')

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).eval()
    cfg = model.config
    rotary = model.model.rotary_emb.to(dev)
    with torch.no_grad():
        # the FP chain lives on the GPU (no per-step host copies)
        xs = [model.model.embed_tokens(seqs[i].long()[None]).to(dev) for i in mine_idx]
    del seqs

    def make_kwargs(x, exact=True):
        # what the model itself passes its layers (sdpa: an explicit boolean
        # causal mask, not is_causal) -- the per-block chain then reproduces
        # the model's hidden states bit-exactly (flatquant/chain_check.py)
        # exact=False (the optimization steps): no mask -> is_causal -> flash.
        T = x.shape[1]
        pos = torch.arange(T, device=x.device)[None]
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()[None, None] if exact else None
        return {'position_embeddings': rotary(x.to(torch.bfloat16), pos), 'position_ids': pos, 'cache_position': pos[0],
                'attention_mask': mask, 'use_cache': False}

    head_dim = getattr(cfg, 'head_dim', None) or cfg.hidden_size // cfg.num_attention_heads
    layers = model.model.layers
    sel = set(range(len(layers))) if not args.layers else {int(x) for x in args.layers.split(',')}
    result = {}
    last = max(sel)   # blocks after the last selected one are not needed
    for l in range(last + 1):
        tb = time.time()
        block = layers[l].to(dev)
        if l in sel:
            groups = qwen_block_groups(block, cfg.num_attention_heads, head_dim)
            res, xs = calibrate_block_seqs(block, xs, make_kwargs, groups=groups, group_size=group_size,
                                           qmax=qmax, weight_only=args.weight_only, epochs=args.epochs,
                                           lr=args.lr, diag_alpha=args.diag_alpha, seed=args.seed * 1000 + l,
                                           n_eval=args.n_eval, log_prefix=f'block {l:2d}')
            for path, e in res.items():
                result[f'model.layers.{l}.{path}'] = {f'fq_{k}': v for k, v in e.items()}
        else:
            with torch.no_grad():
                xs = [_block_out(block(x, **make_kwargs(x))) for x in xs]
        layers[l].to('cpu')
        torch.cuda.empty_cache()
        log.info(f'block {l} calibrated in {time.time() - tb:.0f}s ({time.time() - t0:.0f}s total)')
    if rank == 0:
        meta = dict(vars(args), sequences=len(by_len), tokens=ntok, world=world)
        result['__meta__'] = meta
        torch.save(result, args.out)
        log.info(f'wrote {len(result) - 1} layers to {args.out} ({time.time() - t0:.0f}s total)')
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
