"""FlatQuant baseline: learned Kronecker affine transforms + learnable clipping.

FlatQuant (Sun et al., "FlatQuant: Flatness Matters for LLM Quantization",
ICML 2025, arXiv 2410.09426; reference code github.com/ruikangliu/FlatQuant)
fits, per linear-layer input, an invertible affine transform

    x -> x diag(s) (P1 (x) P2),      W -> W diag(s)^-1 (P1 (x) P2)^-T

(a Kronecker product of two small matrices, plus a per-channel scale), and
per-layer clipping ratios for the weight (per output channel) and the
activation (one scalar), by minimizing each decoder block's output MSE
against the full-precision block, block by block, on full-precision inputs.

Mapping onto WALO (kernel `fwdwalo_FLATQUANT_<int precision>`):
  - every WaloLinear applies its transform locally on the contraction dim, so
    the FlatQuant transforms become per-layer transforms (layers sharing an
    input -- q/k/v, gate/up -- share one transform, as in FlatQuant);
  - the transforms are calibrated once, before QAT, on the base model
    (flatquant_calibrate.py), and stay FIXED during QAT, like TWIST's;
  - the quantizer is the run's own (symmetric group-wise INT, e.g. int3g128),
    with FlatQuant's clipping ratios scaling every group's absmax (weight: one
    ratio per output row; activation: one scalar per layer);
  - o_proj's transform is heads (x) head_dim, applied online (the reference
    merges the head_dim factor into v_proj's output rows instead; WALO
    transforms never touch a layer's output dim);
  - the diag scales are applied online (the reference folds them into the
    RMSNorm weight / up_proj rows; for down_proj's scale the fold into up_proj
    rows is quantization-invariant under per-row group scales anyway);
  - no K-cache transform (WALO quantizes linear layers only).

Reference recipe reproduced by the calibration: SVD parameterization of each
Kronecker factor (L = U diag(d) V^T, U/V orthogonal via a Cayley map, U/V
initialized random orthogonal, d at ones), SmoothQuant-style diag init with
alpha 0.3 (`sq_style`), clip logits initialized at 4.0 (sigmoid 0.982),
AdamW (default weight decay), lr 5e-3 for transforms and scales and 10x that
for the clipping logits, cosine to lr*1e-3, 15 epochs over 128 x 2048-token
windows at batch 4, loss normalized by its detached value, bf16 autocast over
an fp32 block.
"""
import logging
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)

CLIP_INIT_LOGIT = 4.0
# Per-layer tensors carried by a FLATQUANT WaloLinear (and its sidecar entry):
#   s (in,) diag scale; A1 (n1,n1), A2 (n2,n2) Kronecker factors of P;
#   A1i, A2i their inverse-transposes; wclip (out,) weight clip ratios;
#   aclip () activation clip ratio. All fp32.
FQ_KEYS = ('s', 'A1', 'A2', 'A1i', 'A2i', 'wclip', 'aclip')


def get_decompose_dim(n: int) -> Tuple[int, int]:
    """FlatQuant's factorization n = n1 * n2 (n1 <= n2, n1 + n2 minimal)."""
    a = int(math.sqrt(n))
    if a * a < n:
        a += 1
    while True:
        tmp = a * a - n
        b = int(math.sqrt(tmp))
        if b * b == tmp:
            break
        a += 1
    return a - b, a + b


def kron_apply(t: torch.Tensor, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """t @ (A (x) B) on the last dim of t, without forming the Kronecker
    product (the reference's kronecker_matmul)."""
    shape = t.shape
    x = t.reshape(-1, A.shape[0], B.shape[0])
    x = torch.matmul(torch.matmul(A.t(), x), B)
    return x.reshape(shape)


def kron_apply_t(t: torch.Tensor, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """t @ (A (x) B)^T."""
    return kron_apply(t, A.t(), B.t())


# ---------------------------------------------------------------- QAT side
def _mats(module, dtype):
    c = module._fq_cast
    if c is None or c[0] != dtype:
        c = (dtype, tuple(getattr(module, f'fq_{k}').to(dtype) for k in ('A1', 'A2', 'A1i', 'A2i')))
        module._fq_cast = c
    return c[1]


def transform_x(module, t):
    """x -> x diag(s) (A1 (x) A2), in t's dtype (bf16 operands, fp32 accumulation,
    like the WUSH default apply mode)."""
    A1, A2, _, _ = _mats(module, t.dtype)
    return kron_apply(t * module.fq_s.to(t.dtype), A1, A2)


def transform_w(module, t):
    """W -> W diag(s)^-1 (A1 (x) A2)^-T."""
    _, _, A1i, A2i = _mats(module, t.dtype)
    return kron_apply(t / module.fq_s.to(t.dtype), A1i, A2i)


def untransform_x(module, g):
    """Gradient w.r.t. x from the gradient w.r.t. transform_x(x): g T^T."""
    A1, A2, _, _ = _mats(module, g.dtype)
    return kron_apply_t(g, A1, A2) * module.fq_s.to(g.dtype)


def untransform_w(module, g):
    """Gradient w.r.t. W from the gradient w.r.t. transform_w(W)."""
    _, _, A1i, A2i = _mats(module, g.dtype)
    return kron_apply_t(g, A1i, A2i) / module.fq_s.to(g.dtype)


def clipped_int_group_quant(x: torch.Tensor, group_size: int, qmax: int,
                            clip: Optional[torch.Tensor]) -> torch.Tensor:
    """Symmetric group-wise INT quantize-dequantize (walo_helpers'
    _simulated_int_group_quant) with every group's absmax scaled by `clip`
    (a scalar, or one ratio per row of x). fp32 arithmetic, returns x.dtype."""
    shape, dtype = x.shape, x.dtype
    xf = x.to(torch.float32).unflatten(-1, (-1, group_size))
    amax = xf.abs().amax(dim=-1, keepdim=True)
    if clip is not None:
        c = clip.to(torch.float32)
        if c.dim() == 1:          # per row: (rows,) -> (rows, 1, 1)
            c = c.reshape(-1, 1, 1)
        amax = amax * c
    scales = (amax / qmax).clamp(min=1e-8)
    q = (xf / scales).round().clamp(-qmax, qmax) * scales
    return q.reshape(shape).to(dtype)


# ---------------------------------------------------------------- calibration
def _random_orthogonal(n: int, generator: torch.Generator) -> torch.Tensor:
    """QR of a Gaussian matrix with the sign correction (Haar-distributed),
    as the reference's get_random_orthg."""
    a = torch.randn(n, n, generator=generator, dtype=torch.float64)
    q, r = torch.linalg.qr(a)
    q = q * torch.sign(torch.diagonal(r)).unsqueeze(0)
    return q.to(torch.float32)


class _CayleyOrthogonal(torch.nn.Module):
    """Q = (I + K)^-1 (I - K) Q0 with K skew-symmetric (K = 0 at init, so
    Q = Q0): an orthogonal matrix parameterized by an unconstrained square."""

    def __init__(self, q0: torch.Tensor):
        super().__init__()
        self.register_buffer('q0', q0)
        self.raw = torch.nn.Parameter(torch.zeros_like(q0))

    def forward(self) -> torch.Tensor:
        k = self.raw.triu(1)
        k = k - k.t()
        eye = torch.eye(k.shape[0], device=k.device, dtype=k.dtype)
        return torch.linalg.solve(eye + k, eye - k) @ self.q0


class _SVDFactor(torch.nn.Module):
    """L = U diag(d) V^T, inverse-transpose U diag(1/d) V^T in closed form
    (the reference's default SVD parameterization)."""

    def __init__(self, n: int, generator: torch.Generator):
        super().__init__()
        self.u = _CayleyOrthogonal(_random_orthogonal(n, generator))
        self.v = _CayleyOrthogonal(_random_orthogonal(n, generator))
        self.d = torch.nn.Parameter(torch.ones(n))

    def mats(self) -> Tuple[torch.Tensor, torch.Tensor]:
        u, v = self.u(), self.v()
        return (u * self.d) @ v.t(), (u / self.d) @ v.t()


class FlatTransform(torch.nn.Module):
    """One learnable FlatQuant transform for an input of width n1*n2."""

    def __init__(self, n1: int, n2: int, generator: torch.Generator,
                 diag_init: Optional[torch.Tensor] = None):
        super().__init__()
        self.n1, self.n2 = n1, n2
        self.f1 = _SVDFactor(n1, generator)
        self.f2 = _SVDFactor(n2, generator)
        self.s = torch.nn.Parameter(diag_init.clone().float() if diag_init is not None
                                    else torch.ones(n1 * n2))

    def mats(self):
        A1, A1i = self.f1.mats()
        A2, A2i = self.f2.mats()
        return A1, A2, A1i, A2i

    @torch.no_grad()
    def export(self) -> Dict[str, torch.Tensor]:
        """Final fp32 tensors; the inverses are taken in fp64 from the SVD
        factors (exactly the closed form the training used)."""
        out = {'s': self.s.detach().float().clone()}
        for name, f in (('1', self.f1), ('2', self.f2)):
            u, v, d = f.u().double(), f.v().double(), f.d.double()
            out[f'A{name}'] = ((u * d) @ v.t()).float()
            out[f'A{name}i'] = ((u / d) @ v.t()).float()
        return out


def _round_ste(x):
    return (x.round() - x).detach() + x


def fake_quant_ste(x: torch.Tensor, group_size: int, qmax: int, clip: torch.Tensor) -> torch.Tensor:
    """Differentiable clipped group-wise symmetric fake quant (round STE;
    gradients reach x and the clip ratio, as in the reference's quantizers)."""
    shape = x.shape
    xf = x.float().unflatten(-1, (-1, group_size))
    amax = xf.abs().amax(dim=-1, keepdim=True)
    c = clip.reshape(-1, 1, 1) if clip.dim() == 1 else clip
    scale = (amax * c / qmax).clamp(min=1e-8)
    q = torch.clamp(_round_ste(xf / scale), -qmax, qmax) * scale
    return q.reshape(shape)


class FlatCalibLinear(torch.nn.Module):
    """Calibration-time stand-in for one linear layer: frozen weight, shared
    FlatTransform, own clipping logits, fake-quantized forward."""

    def __init__(self, linear: torch.nn.Linear, trans: FlatTransform,
                 group_size: int, qmax: int, weight_only: bool = False):
        super().__init__()
        assert linear.bias is None
        self.weight = torch.nn.Parameter(linear.weight.detach().float().clone(), requires_grad=False)
        self.trans = trans
        self.group_size, self.qmax, self.weight_only = group_size, qmax, weight_only
        self.wclip_logit = torch.nn.Parameter(torch.full((linear.out_features,), CLIP_INIT_LOGIT))
        self.aclip_logit = torch.nn.Parameter(torch.full((), CLIP_INIT_LOGIT))

    def forward(self, x):
        A1, A2, A1i, A2i = self.trans.mats()
        s = self.trans.s
        w = kron_apply(self.weight / s, A1i, A2i)
        wq = fake_quant_ste(w, self.group_size, self.qmax, torch.sigmoid(self.wclip_logit))
        xt = kron_apply(x * s.to(x.dtype), A1.to(x.dtype), A2.to(x.dtype))
        if not self.weight_only:
            xt = fake_quant_ste(xt, self.group_size, self.qmax, torch.sigmoid(self.aclip_logit))
        return F.linear(xt.to(x.dtype), wq.to(x.dtype))


def qwen_block_groups(block, num_heads: int, head_dim: int) -> List[Tuple[List[str], Tuple[int, int]]]:
    """[(member linear paths, (n1, n2))] for one Llama/Qwen decoder block:
    the transform groups FlatQuant uses (ln_trans, o_trans x vcache_trans,
    up_gate_trans, down_trans)."""
    hidden = block.self_attn.q_proj.in_features
    inter = block.mlp.down_proj.in_features
    return [
        (['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj'], get_decompose_dim(hidden)),
        (['self_attn.o_proj'], (num_heads, head_dim)),
        (['mlp.gate_proj', 'mlp.up_proj'], get_decompose_dim(hidden)),
        (['mlp.down_proj'], get_decompose_dim(inter)),
    ]


def _get(mod, path):
    for p in path.split('.'):
        mod = getattr(mod, p)
    return mod


def _set(mod, path, value):
    parent, _, leaf = path.rpartition('.')
    setattr(_get(mod, parent) if parent else mod, leaf, value)


@torch.no_grad()
def _input_absmax(block, inputs, kwargs, paths, batch_size):
    """Per-channel abs-max of each linear's FP input over the calibration set."""
    stats: Dict[str, torch.Tensor] = {}

    def hook(mod, args, path):
        a = args[0].detach().abs().reshape(-1, args[0].shape[-1]).amax(0).float()
        stats[path] = a if path not in stats else torch.maximum(stats[path], a)

    hs = [_get(block, p).register_forward_pre_hook(lambda m, a, p=p: hook(m, a, p)) for p in paths]
    try:
        for i in range(0, inputs.shape[0], batch_size):
            block(inputs[i:i + batch_size], **kwargs)
    finally:
        for h in hs:
            h.remove()
    return stats


def _block_out(out):
    return out[0] if isinstance(out, (tuple, list)) else out


@torch.no_grad()
def _eval_mse(block, inputs, targets, kwargs, batch_size):
    tot = 0.0
    for i in range(0, inputs.shape[0] - batch_size + 1, batch_size):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = _block_out(block(inputs[i:i + batch_size], **kwargs))
        tot += F.mse_loss(out.float(), targets[i:i + batch_size]).item()
    return tot / max(1, inputs.shape[0] // batch_size)


@torch.no_grad()
def _baseline_mse(block, originals, inputs, targets, kwargs, groups, group_size, qmax,
                  weight_only, batch_size, gen):
    """Block output MSE of two reference points under the same quantizer, no
    clipping: 'identity' (no transform) and 'rotation' (FlatQuant's random
    orthogonal Kronecker init alone, no scale -- a Hadamard-like rotation)."""
    res = {}
    for kind in ('identity', 'rotation'):
        for paths, (n1, n2) in groups:
            t = FlatTransform(n1, n2, gen).to(inputs.device)
            if kind == 'identity':
                for f in (t.f1, t.f2):
                    f.u.q0.copy_(torch.eye(f.u.q0.shape[0]))
                    f.v.q0.copy_(torch.eye(f.v.q0.shape[0]))
            for p in paths:
                c = FlatCalibLinear(originals[p], t, group_size, qmax, weight_only).to(inputs.device)
                c.wclip_logit.fill_(30.0)
                c.aclip_logit.fill_(30.0)
                _set(block, p, c)
        res[kind] = _eval_mse(block, inputs, targets, kwargs, batch_size)
    return res


def calibrate_block(block: torch.nn.Module, inputs: torch.Tensor, kwargs: dict, *,
                    groups, group_size: int, qmax: int, weight_only: bool = False,
                    epochs: int = 15, batch_size: int = 4, lr: float = 5e-3,
                    diag_alpha: float = 0.3, seed: int = 0, learn_clip: bool = True,
                    log_prefix: str = '') -> Dict[str, Dict[str, torch.Tensor]]:
    """FlatQuant calibration of one decoder block (reference train_utils.cali_flat_quant).

    inputs: (N, T, hidden) FP inputs of the block (the FP chain), on the block's
    device. kwargs: the block's other call arguments (position embeddings,
    mask), valid for any batch of the inputs. The block is modified in place
    while training and restored before returning. Returns
    {linear path within the block: {FQ_KEYS...}} (fp32, cpu).
    """
    device = inputs.device
    orig_dtype = next(block.parameters()).dtype
    block.float()
    try:
        # FP targets: the fp32 block on the FP inputs, outside autocast
        with torch.no_grad():
            targets = torch.cat([_block_out(block(inputs[i:i + batch_size].float(), **kwargs)).float()
                                 for i in range(0, inputs.shape[0], batch_size)])
        all_paths = [p for paths, _ in groups for p in paths]
        x_amax = _input_absmax(block, inputs.float(), kwargs, [paths[0] for paths, _ in groups], batch_size)

        gen = torch.Generator().manual_seed(seed)
        originals = {p: _get(block, p) for p in all_paths}
        calib: Dict[str, FlatCalibLinear] = {}
        transforms = []
        for paths, (n1, n2) in groups:
            w_amax = torch.cat([originals[p].weight.detach().float() for p in paths]).abs().amax(0)
            # reference get_init_scale (sq_style): w^(1-a) / x^a, clamped at 1e-5
            # (the reference's running max starts at 1e-5, so a dead channel never divides by 0)
            diag = (w_amax.pow(1 - diag_alpha) / x_amax[paths[0]].clamp(min=1e-5).pow(diag_alpha)).clamp(min=1e-5)
            trans = FlatTransform(n1, n2, gen, diag_init=diag.cpu()).to(device)
            transforms.append(trans)
            for p in paths:
                calib[p] = FlatCalibLinear(originals[p], trans, group_size, qmax, weight_only).to(device)
                _set(block, p, calib[p])
        for p in block.parameters():
            p.requires_grad_(False)
        trans_params, clip_params = [], []
        for t in transforms:
            for p in t.parameters():
                p.requires_grad_(True)
                trans_params.append(p)
        for c in calib.values():
            if not learn_clip:      # sigmoid(30) == 1.0 exactly in fp32
                c.wclip_logit.data.fill_(30.0)
                c.aclip_logit.data.fill_(30.0)
                continue
            for p in (c.wclip_logit, c.aclip_logit):
                p.requires_grad_(True)
                clip_params.append(p)
        groups_ = [{'params': trans_params, 'lr': lr}]
        if clip_params:
            groups_.append({'params': clip_params, 'lr': lr * 10})
        opt = torch.optim.AdamW(groups_)
        n = inputs.shape[0]
        steps = epochs * (n // batch_size)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 1e-3)
        first = last = None
        with torch.enable_grad():
            for ep in range(epochs):
                ep_loss = 0.0
                for i in range(0, n - batch_size + 1, batch_size):
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        out = _block_out(block(inputs[i:i + batch_size], **kwargs))
                    loss = F.mse_loss(out.float(), targets[i:i + batch_size])
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'{log_prefix} non-finite calibration loss at epoch {ep}')
                    ep_loss += loss.item()
                    opt.zero_grad(set_to_none=True)
                    (loss / loss.detach()).backward()
                    opt.step()
                    sched.step()
                ep_loss /= max(1, n // batch_size)
                first = ep_loss if first is None else first
                last = ep_loss
                log.info(f'{log_prefix} epoch {ep:2d} mse {ep_loss:.4e}')
        final = _eval_mse(block, inputs, targets, kwargs, batch_size)
        base = _baseline_mse(block, originals, inputs, targets, kwargs, groups, group_size, qmax,
                             weight_only, batch_size, torch.Generator().manual_seed(seed + 7))
        log.info(f'{log_prefix} block-output mse: identity {base["identity"]:.4e}  '
                 f'rotation {base["rotation"]:.4e}  flatquant {final:.4e}')
        result = {}
        exported = {id(t): t.export() for t in transforms}
        for p, c in calib.items():
            e = dict(exported[id(c.trans)])
            if learn_clip:
                e['wclip'] = torch.sigmoid(c.wclip_logit.detach()).float().cpu()
                e['aclip'] = torch.sigmoid(c.aclip_logit.detach()).float().cpu()
            else:
                e['wclip'] = torch.ones(c.weight.shape[0])
                e['aclip'] = torch.tensor(1.0)
            e['mse'] = torch.tensor([base['identity'], base['rotation'], final])
            result[p] = {k: v.cpu() for k, v in e.items()}
        log.info(f'{log_prefix} done: mse epoch0 {first:.4e} -> last {last:.4e}')
        for p in all_paths:
            _set(block, p, originals[p])
    finally:
        block.to(orig_dtype)
    return result


# ------------------------------------------- learned clipping on a fixed transform
class FixedCalibLinear(torch.nn.Module):
    """Calibration-time stand-in for a linear with a FIXED WUSH block transform
    (T_x/T_w from a TWIST sidecar) and FlatQuant's learnable clipping logits."""

    def __init__(self, linear: torch.nn.Linear, T_x: torch.Tensor, T_w: torch.Tensor,
                 group_size: int, qmax: int, weight_only: bool = False):
        super().__init__()
        from .wush_online import apply_transform
        self._apply_t = apply_transform
        self.weight = torch.nn.Parameter(linear.weight.detach().float().clone(), requires_grad=False)
        self.register_buffer('T_x', T_x.float())
        self.register_buffer('T_w', T_w.float())
        self.group_size, self.qmax, self.weight_only = group_size, qmax, weight_only
        self.wclip_logit = torch.nn.Parameter(torch.full((linear.out_features,), CLIP_INIT_LOGIT))
        self.aclip_logit = torch.nn.Parameter(torch.full((), CLIP_INIT_LOGIT))

    def forward(self, x):
        # the QAT forward applies T in bf16 (WUSH default); calibrate on the
        # same bf16-transformed operands
        w = self._apply_t(self.weight.to(torch.bfloat16), self.T_w)
        wq = fake_quant_ste(w, self.group_size, self.qmax, torch.sigmoid(self.wclip_logit))
        xt = self._apply_t(x.to(torch.bfloat16), self.T_x)
        if not self.weight_only:
            xt = fake_quant_ste(xt, self.group_size, self.qmax, torch.sigmoid(self.aclip_logit))
        return F.linear(xt.to(torch.bfloat16), wq.to(torch.bfloat16))


def calibrate_block_clips(block: torch.nn.Module, inputs: torch.Tensor, kwargs: dict, *,
                          transforms: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
                          group_size: int, qmax: int, weight_only: bool = False,
                          epochs: int = 15, batch_size: int = 4, lr: float = 5e-3,
                          log_prefix: str = '') -> Dict[str, Dict[str, torch.Tensor]]:
    """FlatQuant's clipping calibration (LCT: per-row weight and per-layer
    activation ratios, block-output MSE on the FP chain, AdamW at lr*10 with a
    cosine schedule, loss / its detached value) with every linear's transform
    FIXED to the given T_x/T_w. Returns {path: {'fq_wclip', 'fq_aclip', 'mse'}};
    mse = [identity, transform without clipping, transform with clipping]."""
    device = inputs.device
    orig_dtype = next(block.parameters()).dtype
    block.float()
    try:
        with torch.no_grad():
            targets = torch.cat([_block_out(block(inputs[i:i + batch_size].float(), **kwargs)).float()
                                 for i in range(0, inputs.shape[0], batch_size)])
        originals = {p: _get(block, p) for p in transforms}
        calib = {}
        for p, (T_x, T_w) in transforms.items():
            calib[p] = FixedCalibLinear(originals[p], T_x.to(device), T_w.to(device),
                                        group_size, qmax, weight_only).to(device)
            _set(block, p, calib[p])
        for prm in block.parameters():
            prm.requires_grad_(False)
        # reference points: identity (no transform, no clip) and the transform without clipping
        with torch.no_grad():
            for c in calib.values():
                c.wclip_logit.fill_(30.0)
                c.aclip_logit.fill_(30.0)
        mse_noclip = _eval_mse(block, inputs, targets, kwargs, batch_size)
        with torch.no_grad():
            for c in calib.values():
                c.wclip_logit.fill_(CLIP_INIT_LOGIT)
                c.aclip_logit.fill_(CLIP_INIT_LOGIT)
        clip_params = []
        for c in calib.values():
            for prm in (c.wclip_logit, c.aclip_logit):
                prm.requires_grad_(True)
                clip_params.append(prm)
        opt = torch.optim.AdamW([{'params': clip_params, 'lr': lr * 10}])
        n = inputs.shape[0]
        steps = epochs * (n // batch_size)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 10 * 1e-3)
        best = (float('inf'), None)
        with torch.enable_grad():
            for ep in range(epochs):
                ep_loss = 0.0
                for i in range(0, n - batch_size + 1, batch_size):
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        out = _block_out(block(inputs[i:i + batch_size], **kwargs))
                    loss = F.mse_loss(out.float(), targets[i:i + batch_size])
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'{log_prefix} non-finite clip-calibration loss at epoch {ep}')
                    ep_loss += loss.item()
                    opt.zero_grad(set_to_none=True)
                    (loss / loss.detach()).backward()
                    opt.step()
                    sched.step()
                # safeguards (not in the reference, whose transform co-adapts with
                # the clips): keep the best epoch's ratios, measured on the full set
                ev = _eval_mse(block, inputs, targets, kwargs, batch_size)
                log.info(f'{log_prefix} epoch {ep:2d} mse {ep_loss / max(1, n // batch_size):.4e} (eval {ev:.4e})')
                if ev < best[0]:
                    best = (ev, [prm.detach().clone() for prm in clip_params])
        with torch.no_grad():
            if best[0] < mse_noclip:
                for prm, v in zip(clip_params, best[1]):
                    prm.copy_(v)
            else:   # ... and never end worse than the transform without clipping
                log.info(f'{log_prefix} clipping never beat no clipping ({best[0]:.4e} >= '
                         f'{mse_noclip:.4e}): falling back to ratios of 1')
                for prm in clip_params:
                    prm.fill_(30.0)
        mse_clip = _eval_mse(block, inputs, targets, kwargs, batch_size)
        # identity reference: plain quantized linears, no transform, no clipping
        for p, (T_x, _) in transforms.items():
            eye = torch.eye(T_x.shape[-1], device=device).expand_as(T_x).contiguous()
            c = FixedCalibLinear(originals[p], eye, eye, group_size, qmax, weight_only).to(device)
            with torch.no_grad():
                c.wclip_logit.fill_(30.0)
                c.aclip_logit.fill_(30.0)
            _set(block, p, c)
        mse_id = _eval_mse(block, inputs, targets, kwargs, batch_size)
        log.info(f'{log_prefix} block-output mse: identity {mse_id:.4e}  transform {mse_noclip:.4e}  '
                 f'transform+clip {mse_clip:.4e}')
        result = {}
        for p, c in calib.items():
            result[p] = {'fq_wclip': torch.sigmoid(c.wclip_logit.detach()).float().cpu(),
                         'fq_aclip': torch.sigmoid(c.aclip_logit.detach()).float().cpu(),
                         'fq_mse': torch.tensor([mse_id, mse_noclip, mse_clip])}
        for p in transforms:
            _set(block, p, originals[p])
    finally:
        block.to(orig_dtype)
    return result


# ------------------------------- calibration on variable-length sequences (DDP)
def _dist():
    import torch.distributed as dist
    return dist if dist.is_available() and dist.is_initialized() else None


def _all_reduce(t, op='sum'):
    d = _dist()
    if d is not None:
        d.all_reduce(t, op=d.ReduceOp.MAX if op == 'max' else d.ReduceOp.SUM)
        if op == 'mean':
            t /= d.get_world_size()
    return t


def _seq_mean_mse(block, xs, ys, make_kwargs, idx, device):
    """Mean over sequences (and ranks) of the per-sequence block-output MSE."""
    tot = torch.zeros((), device=device, dtype=torch.float64)
    with torch.no_grad():
        for i in idx:
            x = xs[i].to(device, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = _block_out(block(x, **make_kwargs(x, exact=False)))
            tot += F.mse_loss(out.float(), ys[i].to(device, non_blocking=True))
    tot /= max(1, len(idx))
    return _all_reduce(tot, 'mean').item()


def calibrate_block_seqs(block: torch.nn.Module, xs: List[torch.Tensor], make_kwargs, *,
                         groups, group_size: int, qmax: int, weight_only: bool = False,
                         epochs: int = 15, lr: float = 5e-3, diag_alpha: float = 0.3,
                         seed: int = 0, n_eval: int = 32, log_prefix: str = ''):
    """FlatQuant calibration (no learned clipping) of one decoder block on
    variable-length sequences, data-parallel across ranks.

    The same recipe as calibrate_block(learn_clip=False) -- SmoothQuant-style
    scale init, Cayley/SVD Kronecker factors, AdamW at `lr`, cosine to
    lr*1e-3, MSE to the fp32 block's output, loss divided by its detached
    value, `epochs` passes -- but each rank holds a shard of sequences of
    different lengths (xs: (1, T_i, hidden) bf16 FP-chain inputs on the GPU, the
    SAME count on every rank) and every step takes one sequence per rank and
    averages the transform gradients across ranks (global batch = world size).
    make_kwargs(x, exact=True) builds the block's other arguments for one
    sequence: exact=True reproduces the model's own call (explicit causal
    mask, bit-exact FP chain) and is used for the chain and the targets;
    the optimization steps and the MSE evals use exact=False (is_causal ->
    flash attention, which skips the masked half; bf16-noise-level
    difference). xs, the targets and next_inputs stay on the GPU (no
    per-step host copies). Steps visit the length-sorted positions in a shared random
    order, so the ranks process sequences of similar length at each step.

    Returns (result, next_inputs): result as calibrate_block's (mse =
    [identity, rotation, flatquant], measured on the first n_eval sequences
    sequences of each rank, spread over the length range), next_inputs the
    original-dtype block's outputs on xs (the FP chain's inputs for the next
    block, on the GPU). Memory: xs, the fp32 targets and next_inputs are all
    resident, ~8 bytes x hidden per token per rank on top of the block.
    """
    device = torch.device('cuda', torch.cuda.current_device())
    n = len(xs)
    cnt = torch.tensor([n], device=device)
    if _dist() is not None:
        lo, hi = _all_reduce(cnt.clone(), 'max'), _all_reduce(-cnt.clone(), 'max')
        if lo.item() != -hi.item():
            raise ValueError(f'{log_prefix} ranks hold different sequence counts')
    order = sorted(range(n), key=lambda i: xs[i].shape[1])
    with torch.no_grad():   # the FP chain continues in the model's dtype
        nxt = []
        for x in xs:
            xd = x.to(device, non_blocking=True)
            nxt.append(_block_out(block(xd, **make_kwargs(xd))))
    orig_dtype = next(block.parameters()).dtype
    block.float()
    try:
        all_paths = [p for paths, _ in groups for p in paths]
        first_paths = [paths[0] for paths, _ in groups]
        amax: Dict[str, torch.Tensor] = {}

        def hook(mod, args, path):
            a = args[0].detach().abs().reshape(-1, args[0].shape[-1]).amax(0).float()
            amax[path] = a if path not in amax else torch.maximum(amax[path], a)
        hs = [_get(block, p).register_forward_pre_hook(lambda m, a, p=p: hook(m, a, p)) for p in first_paths]
        ys = []
        try:
            with torch.no_grad():   # fp32 targets (fp32 block, outside autocast) + input abs-max
                for x in xs:
                    xd = x.to(device, non_blocking=True).float()
                    ys.append(_block_out(block(xd, **make_kwargs(xd))).float())
        finally:
            for h in hs:
                h.remove()
        for p in first_paths:
            _all_reduce(amax[p], 'max')

        gen = torch.Generator().manual_seed(seed)
        originals = {p: _get(block, p) for p in all_paths}
        calib: Dict[str, FlatCalibLinear] = {}
        transforms = []
        for paths, (n1, n2) in groups:
            w_amax = torch.cat([originals[p].weight.detach().float() for p in paths]).abs().amax(0)
            diag = (w_amax.pow(1 - diag_alpha) / amax[paths[0]].clamp(min=1e-5).pow(diag_alpha)).clamp(min=1e-5)
            trans = FlatTransform(n1, n2, gen, diag_init=diag.cpu()).to(device)
            transforms.append(trans)
            for p in paths:
                calib[p] = FlatCalibLinear(originals[p], trans, group_size, qmax, weight_only).to(device)
                calib[p].wclip_logit.data.fill_(30.0)   # sigmoid(30) == 1.0: no clipping
                calib[p].aclip_logit.data.fill_(30.0)
                _set(block, p, calib[p])
        for p in block.parameters():
            p.requires_grad_(False)
        params = [p for t in transforms for p in t.parameters()]
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW([{'params': params, 'lr': lr}])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * n, eta_min=lr * 1e-3)
        perm_gen = torch.Generator().manual_seed(seed + 1)   # same on every rank
        first = last = None
        with torch.enable_grad():
            for ep in range(epochs):
                ep_loss = torch.zeros((), device=device, dtype=torch.float64)
                nonfinite = torch.zeros((), device=device)
                for j in torch.randperm(n, generator=perm_gen).tolist():
                    i = order[j]
                    x = xs[i].to(device, non_blocking=True)
                    y = ys[i].to(device, non_blocking=True)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        out = _block_out(block(x, **make_kwargs(x, exact=False)))
                    loss = F.mse_loss(out.float(), y)
                    ep_loss += loss.detach()
                    opt.zero_grad(set_to_none=True)
                    (loss / loss.detach()).backward()
                    # one collective per step: the gradients plus a non-finite flag,
                    # checked at the epoch's end (no per-step host sync)
                    flat = torch.cat([p.grad.reshape(-1) for p in params]
                                     + [(~torch.isfinite(loss.detach())).float().reshape(1)])
                    _all_reduce(flat, 'mean')
                    o = 0
                    for p in params:
                        p.grad.copy_(flat[o:o + p.numel()].view_as(p.grad))
                        o += p.numel()
                    nonfinite += flat[-1]
                    opt.step()
                    sched.step()
                if nonfinite.item() != 0:   # nonzero (or NaN) once any rank saw a non-finite loss
                    raise FloatingPointError(f'{log_prefix} non-finite calibration loss in epoch {ep}')
                ep_loss = _all_reduce(ep_loss / n, 'mean').item()
                first = ep_loss if first is None else first
                last = ep_loss
                log.info(f'{log_prefix} epoch {ep:2d} mse {ep_loss:.4e}')
        # every (n/n_eval)-th sequence in length order: a length-representative subset
        # (the caller's xs may be length-sorted; the first n_eval would be the longest)
        ev = [order[k] for k in torch.linspace(0, n - 1, min(n_eval, n)).round().long().unique().tolist()]
        final = _seq_mean_mse(block, xs, ys, make_kwargs, ev, device)
        bgen = torch.Generator().manual_seed(seed + 7)
        base = {}
        with torch.no_grad():
            for kind in ('identity', 'rotation'):
                for paths, (n1, n2) in groups:
                    t = FlatTransform(n1, n2, bgen).to(device)
                    if kind == 'identity':
                        for f in (t.f1, t.f2):
                            f.u.q0.copy_(torch.eye(f.u.q0.shape[0]))
                            f.v.q0.copy_(torch.eye(f.v.q0.shape[0]))
                    for p in paths:
                        c = FlatCalibLinear(originals[p], t, group_size, qmax, weight_only).to(device)
                        c.wclip_logit.fill_(30.0)
                        c.aclip_logit.fill_(30.0)
                        _set(block, p, c)
                base[kind] = _seq_mean_mse(block, xs, ys, make_kwargs, ev, device)
        log.info(f'{log_prefix} block-output mse: identity {base["identity"]:.4e}  '
                 f'rotation {base["rotation"]:.4e}  flatquant {final:.4e}')
        exported = {id(t): t.export() for t in transforms}
        result = {}
        for p, c in calib.items():
            e = dict(exported[id(c.trans)])
            e['wclip'] = torch.ones(c.weight.shape[0])
            e['aclip'] = torch.tensor(1.0)
            e['mse'] = torch.tensor([base['identity'], base['rotation'], final])
            result[p] = {k: v.cpu() for k, v in e.items()}
        log.info(f'{log_prefix} done: mse epoch0 {first:.4e} -> last {last:.4e}')
        for p in all_paths:
            _set(block, p, originals[p])
    finally:
        block.to(orig_dtype)
    return result, nxt
