import dataclasses
import logging
from dataclasses import dataclass
from typing import Optional

import torch

from ..functional.hadamard import is_pow2
from . import fwdwalo_fns
from .walo_helpers import INT_GROUP_PRECISION_RE, _quantize_fn_by_precision

log = logging.getLogger(__name__)

_PRECISIONS = ('int8', 'int4', 'nvfp', 'nvfp_four_over_six', 'nvfp_triton', 'mxfp')
_FLAGS = ('fixed', 'weightonly', 'had-fallback', 'clip')  # underscores separate toggles; hyphens live inside one


@dataclass(frozen=True)
class KernelSpec:
    """Parsed form of a WALO kernel name — the single source of truth that
    every consumer (module init, autograd fns, train.py preconditions,
    checkpointing) reads instead of re-matching substrings."""
    transformation: str          # 'hadamard' | 'wush' | 'wwush' | 'identity' | 'roste' | 'flatquant'
    group_size: Optional[int]    # None = full-dim
    precision: str               # one of _PRECISIONS
    fixed: bool
    weight_only: bool
    had_fallback: bool           # WUSH only: swap ill-conditioned blocks / failed
                                 # solves for a Hadamard instead of raising
    clip: bool = False           # fixed WUSH only: FlatQuant-style learned clipping
                                 # ratios (calibrated offline, flatquant_calibrate.py
                                 # --fixed_transforms), loaded with the transforms

    @property
    def is_wush(self) -> bool:
        return self.transformation in ('wush', 'wwush')

    @property
    def caches_transforms(self) -> bool:
        """True when the layer calibrates T_x/T_w once and expects them to be
        checkpointed (the walo_transforms.pt sidecar)."""
        return self.is_wush and self.fixed

    @property
    def selects_rotation(self) -> bool:
        """True for the RoSTE baseline: each layer runs either a Hadamard or
        the identity, chosen once before training (qllmt/nn/roste_selection.py)."""
        return self.transformation == 'roste'

    @property
    def is_flatquant(self) -> bool:
        """FlatQuant baseline: learned Kronecker affine transform + clipping
        ratios, calibrated offline (flatquant_calibrate.py) and loaded before
        training (quant_config.flatquant_path); see qllmt/nn/flatquant.py."""
        return self.transformation == 'flatquant'

    @property
    def uses_clip(self) -> bool:
        """Quantizes with per-row weight / per-layer activation clip ratios."""
        return self.is_flatquant or self.clip

    @property
    def needs_sidecar(self) -> bool:
        """True when a checkpoint of this layer is incomplete without the
        walo_transforms.pt sidecar: calibrated T_x/T_w for fixed WUSH, the
        selected rotation for RoSTE, the FlatQuant transform and clipping
        ratios for FLATQUANT."""
        return self.caches_transforms or self.selects_rotation or self.is_flatquant

    def block_size(self, in_features: int) -> int:
        """Effective transform block size: group_size, or the full width.
        Calibration, the forward, and the sidecar shape check must all agree
        on this value — they all call here."""
        return self.group_size or in_features



def parse_kernel_name(kernel_name: str) -> KernelSpec:
    """Parse `fwdwalo_<TRANSFORM>[_fixed][_weightonly][_had-fallback]_<PRECISION>`,
    e.g. fwdwalo_WUSHG16_fixed_nvfp or fwdwalo_H_int8.

    'fwdwalo' says what the family does: only the FORWARD matmul is quantized
    (unlike HALO's halo0/1/2 specs, whose numeric levels count Hadamard
    coverage while all three GEMMs run in low precision — the numbering axes
    are unrelated, hence the name instead of a number)."""
    segments = kernel_name.split('_')
    if len(segments) < 3:
        raise ValueError(f'Unsupported WALO kernel name: {kernel_name!r}')
    level, transform_token, rest = segments[0], segments[1], segments[2:]

    if level != 'fwdwalo':
        raise ValueError(f'Unsupported WALO level: {kernel_name!r}')

    group_size: Optional[int] = None
    if transform_token == 'H':
        transformation = 'hadamard'
    elif transform_token.startswith('HG'):
        transformation, group_size = 'hadamard', int(transform_token[2:])
    elif transform_token == 'WUSH':
        transformation = 'wush'
    elif transform_token.startswith('WUSHG'):
        transformation, group_size = 'wush', int(transform_token[5:])
    elif transform_token.startswith('WWUSHG'):
        transformation, group_size = 'wwush', int(transform_token[6:])
    elif transform_token == 'I':
        transformation = 'identity'
    elif transform_token == 'ROSTE':
        transformation = 'roste'
    elif transform_token.startswith('ROSTEG'):
        transformation, group_size = 'roste', int(transform_token[6:])
    elif transform_token == 'FLATQUANT':
        transformation = 'flatquant'
    else:
        raise ValueError(f'Unsupported transformation in kernel name: {kernel_name!r}')
    if group_size is not None and not (group_size > 1 and is_pow2(group_size)):
        raise ValueError(f'Invalid transformation group size {group_size} in {kernel_name!r}')

    flags = {seg for seg in rest if seg in _FLAGS}
    precision = '_'.join(seg for seg in rest if seg not in _FLAGS)
    is_int_group = INT_GROUP_PRECISION_RE.fullmatch(precision) is not None   # int<B>g<N>: group-wise INT4/INT3
    if precision not in _PRECISIONS and not is_int_group:
        raise ValueError(f'Unsupported precision {precision!r} in {kernel_name!r}')

    had_fallback = 'had-fallback' in flags
    if had_fallback and transformation not in ('wush', 'wwush'):
        raise ValueError(
            f'_had-fallback only applies to WUSH transforms (it governs the '
            f'ill-conditioned-block fallback of the WUSH solve): {kernel_name!r}')

    if transformation == 'roste' and 'fixed' in flags:
        raise ValueError(
            f'_fixed has no meaning for ROSTE (the per-layer H/I choice is always '
            f'selected once and kept): {kernel_name!r}')

    if transformation == 'flatquant':
        if not is_int_group:
            raise ValueError(f'FLATQUANT supports the group-wise int<B>g<N> precisions only '
                             f'(its clipping ratios scale the group absmax): {kernel_name!r}')
        if 'fixed' in flags:
            raise ValueError(f'_fixed has no meaning for FLATQUANT (its transforms are always '
                             f'calibrated offline and kept fixed): {kernel_name!r}')

    if 'clip' in flags and not (transformation in ('wush', 'wwush') and 'fixed' in flags and is_int_group):
        raise ValueError(f'_clip applies to fixed WUSH kernels with an int<B>g<N> precision '
                         f'(FLATQUANT always clips): {kernel_name!r}')

    return KernelSpec(
        transformation=transformation,
        group_size=group_size,
        precision=precision,
        fixed='fixed' in flags,
        weight_only='weightonly' in flags,
        had_fallback=had_fallback,
        clip='clip' in flags,
    )


class WaloLinear(torch.nn.Linear):
    """Linear layer with simulated low-precision forward.

    The kernel name string (see parse_kernel_name) encodes the whole
    configuration — fwdwalo_<TRANSFORM>[_fixed][_weightonly][_had-fallback]_<PRECISION>:

    TRANSFORM: H (full-dim Hadamard) | HG<N> (group Hadamard) |
               WUSH (full-dim) | WUSHG<N> (block WUSH) |
               WWUSHG<N> (weight-only WUSH: identity activation gram) |
               I (identity) |
               ROSTE / ROSTEG<N> (RoSTE baseline, arXiv 2502.09003: each
               layer runs H / HG<N> or I, selected before training by
               comparing quantization errors under an all-H and an all-I
               forward — see qllmt/nn/roste_selection.py)
               FLATQUANT (FlatQuant baseline, arXiv 2410.09426: learned
               Kronecker affine transform + clipping ratios, calibrated
               offline and fixed during QAT -- see qllmt/nn/flatquant.py)
               Full-dim H and WUSH work for every size the Hadamard kernels
               support: powers of two and 2^k * K Kronecker sizes (Llama-3
               down_proj 14336 = 512 x 28, Llama-3.2-3B 3072 = 256 x 12).
               Group sizes N must be powers of two. A full-dim WUSH layer
               stores two dense (in, in) fp32 transforms (1.6 GB for 14336).
    PRECISION: int8 | int4 | int4g<N> | int3g<N> | nvfp | nvfp_four_over_six |
               nvfp_triton | mxfp
               int8 = tensor-wise symmetric absmax with the exact integer GEMM
               arithmetic of the HALO simulated kernels (fp32-accumulated
               products of the codes, one fp32 scale epilogue), so
               fwdwalo_H_int8 is HALO-1's forward GEMM with nothing else
               quantized.
    _fixed:    compute T_x/T_w once (first forward) and cache them
    _weightonly: transform but do not quantize the activations
    _had-fallback: (WUSH only) replace ill-conditioned blocks / failed solves
        with a plain Hadamard instead of raising; off by default so a bad
        calibration is loud, not silently degraded

    The backward always reuses the quantized forward operands (autograd
    semantics under a straight-through estimate of the quantizer); the
    backward GEMMs themselves are not quantized.
    """

    def __init__(self,
                 name,
                 in_features,
                 out_features,
                 bias=False,
                 device=None,
                 dtype=None,
                 hq_config=None):

        # this class is with simulated kernels!

        if bias:
            raise NotImplementedError(
                f'WaloLinear does not support bias yet, but layer {name!r} has one '
                '(e.g. Qwen2 attention projections). Exclude biased layers via '
                "wrap_model's exceptions, or use a bias-free model.",
            )

        super(WaloLinear, self).__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)

        self.name = name

        kernel_name = (hq_config or {}).get('kernel', 'fwdwalo_H_int8')
        self.spec = parse_kernel_name(kernel_name)
        self._quantize_fn = None  # resolved lazily: triton precisions import triton
        log.debug(f'{name}: kernel {kernel_name} -> {self.spec}')

        # T_x/T_w are fp32 (n_blocks, gs, gs) block transforms. They are
        # non-persistent so they never enter state_dict() (a calibrated buffer
        # in the state dict would break strict load into a freshly wrapped
        # model); checkpoints carry them in a walo_transforms.pt sidecar.
        self.register_buffer('T_x', None, persistent=False)
        self.register_buffer('T_w', None, persistent=False)

        # (weight._version, quantized transformed weight) reused by eval-mode
        # forwards (see fwdwalo_fns._quantized_weight). Plain attributes on
        # purpose: they must never enter state_dict(). train.py disables the
        # cache on FSDP-wrapped models (the cached copy is computed from the
        # *unsharded* weight and would pin a full bf16 copy per rank).
        self._frozen_qwH_cache = None
        self._qwH_cache_enabled = True

        # FlatQuant (flatquant.FQ_KEYS): fp32, non-persistent like T_x/T_w,
        # loaded from the calibration file or a checkpoint sidecar.
        for k in ('s', 'A1', 'A2', 'A1i', 'A2i', 'wclip', 'aclip'):
            self.register_buffer(f'fq_{k}', None, persistent=False)
        self._fq_cast = None   # (dtype, (A1, A2, A1i, A2i) cast to it)

        # Sequential calibration state (walo_calibration.py). 'normal' is the
        # quantized kernel; 'passthrough' runs a plain bf16 linear (no
        # transform, no quantization); 'accumulate' is passthrough plus the
        # running block gram of the input over the real tokens.
        self._calib_mode = 'normal'
        self._calib_gram = None   # fp32 (in/G, G, G) sum of x x^T
        self._calib_rows = None   # fp32 0-dim count of contributing rows

        # RoSTE: the selected rotation ('hadamard' | 'identity'), None until
        # roste_selection picks it or a sidecar restores it. The per-layer
        # errors behind the choice ride along into the sidecar.
        self._roste_choice = None
        self._roste_spec = None   # spec with the choice substituted (built once)
        self._roste_errors = None

    @property
    def roste_choice(self):
        return self._roste_choice

    @roste_choice.setter
    def roste_choice(self, choice):
        if not self.spec.selects_rotation:
            raise ValueError(f'{self.name}: roste_choice set on a non-ROSTE kernel ({self.spec})')
        if choice not in (None, 'hadamard', 'identity'):
            raise ValueError(f'{self.name}: invalid RoSTE rotation {choice!r}')
        self._roste_choice = choice
        self._roste_spec = (None if choice is None
                            else dataclasses.replace(self.spec, transformation=choice))
        # the eval-mode weight cache is keyed by weight version only; a cached
        # copy transformed under the other rotation must not survive a switch
        self._frozen_qwH_cache = None

    @property
    def active_spec(self) -> KernelSpec:
        """The spec the forward runs: self.spec, except for RoSTE layers,
        where the selected rotation replaces the 'roste' placeholder."""
        if not self.spec.selects_rotation:
            return self.spec
        if self._roste_choice is None:
            raise RuntimeError(
                f'{self.name}: ROSTE layer has no selected rotation. Run the selection '
                f'(train.py does, given quant_config.calib_sequences) or load a checkpoint '
                f'with its walo_transforms.pt sidecar.')
        return self._roste_spec

    @torch.no_grad()
    def _accumulate_calibration(self, x):
        from .walo_context import current_token_mask
        from .wush_online import activation_block_gram_sum
        x2d = x.reshape(-1, x.shape[-1])
        mask = current_token_mask()
        if mask is not None and mask.numel() != x2d.shape[0]:
            raise ValueError(
                f'{self.name}: token mask has {mask.numel()} entries but this forward '
                f'has {x2d.shape[0]} rows')
        gram, n = activation_block_gram_sum(x2d, self.spec.block_size(self.in_features), token_mask=mask)
        if self._calib_gram is None:
            self._calib_gram, self._calib_rows = gram, n
        else:
            self._calib_gram += gram
            self._calib_rows += n

    def _apply(self, fn, recurse=True):
        # Keep T_x/T_w in fp32 through any module-wide cast (.to(dtype),
        # .half(), ...): the transforms' fp32 precision is an invariant
        # (T_w == inv(T_x).t() only holds to bf16 error after a downcast).
        # Device moves are still honored via the post-hoc .to(device).
        t_x, t_w = self.T_x, self.T_w
        fq = {k: getattr(self, f'fq_{k}') for k in ('s', 'A1', 'A2', 'A1i', 'A2i', 'wclip', 'aclip')}
        module = super()._apply(fn, recurse)
        if t_x is not None:
            module.T_x = t_x.to(device=module.weight.device)
            module.T_w = t_w.to(device=module.weight.device)
        for k, v in fq.items():
            if v is not None:
                setattr(module, f'fq_{k}', v.to(device=module.weight.device, dtype=torch.float32))
        module._fq_cast = None
        # A move/cast replaces the weight tensor (its _version restarts), so a
        # stale cache entry could alias the key of the new tensor. Drop it.
        module._frozen_qwH_cache = None
        return module

    def train(self, mode: bool = True):
        if mode:
            # The no-grad weight cache holds a full quantized weight copy; drop
            # it when leaving eval so it does not sit in memory for the rest of
            # training.
            self._frozen_qwH_cache = None
        return super().train(mode)

    @staticmethod
    def from_unquantized(module: torch.nn.Linear, name=None, hq_config=None):
        q_module = WaloLinear(
            name=name,
            in_features=module.in_features,
            out_features=module.out_features,
            bias=module.bias is not None,
            device=module.weight.device,
            dtype=module.weight.dtype,
            hq_config=hq_config,
        )
        with torch.no_grad():
            q_module.weight.data.copy_(module.weight.data)
        return q_module

    @torch.no_grad()
    def unwrap(self):
        module = torch.nn.Linear(
            self.in_features,
            self.out_features,
            bias=False,
            device=self.weight.device,
            dtype=self.weight.dtype
        )
        module.weight.data.copy_(self.weight.data)
        return module

    @property
    def fq_loaded(self) -> bool:
        return self.fq_s is not None

    @property
    def clip_loaded(self) -> bool:
        return self.fq_wclip is not None and self.fq_aclip is not None

    @torch.no_grad()
    def set_clip(self, wclip, aclip):
        """Install learned clipping ratios on a `_clip` WUSH layer."""
        if not self.spec.clip:
            raise ValueError(f'{self.name}: clip ratios set on a kernel without _clip ({self.spec})')
        wclip = wclip.to(device=self.weight.device, dtype=torch.float32)
        aclip = aclip.to(device=self.weight.device, dtype=torch.float32)
        if tuple(wclip.shape) != (self.out_features,) or tuple(aclip.shape) != ():
            raise ValueError(f'{self.name}: clip shapes {tuple(wclip.shape)}, {tuple(aclip.shape)}; '
                             f'expected ({self.out_features},), ()')
        if not (torch.isfinite(wclip).all() and torch.isfinite(aclip)):
            raise ValueError(f'{self.name}: non-finite clip ratios')
        self.fq_wclip, self.fq_aclip = wclip, aclip
        self._frozen_qwH_cache = None

    @torch.no_grad()
    def set_flatquant(self, params):
        """Install FlatQuant tensors {s, A1, A2, A1i, A2i, wclip, aclip}."""
        if not self.spec.is_flatquant:
            raise ValueError(f'{self.name}: FlatQuant parameters set on a non-FLATQUANT kernel ({self.spec})')
        missing = [k for k in ('s', 'A1', 'A2', 'A1i', 'A2i', 'wclip', 'aclip') if k not in params]
        if missing:
            raise ValueError(f'{self.name}: FlatQuant entry lacks {missing}')
        n1, n2 = params['A1'].shape[0], params['A2'].shape[0]
        expect = {'s': (self.in_features,), 'A1': (n1, n1), 'A2': (n2, n2), 'A1i': (n1, n1),
                  'A2i': (n2, n2), 'wclip': (self.out_features,), 'aclip': ()}
        if n1 * n2 != self.in_features:
            raise ValueError(f'{self.name}: Kronecker factors {n1}x{n2} != in_features {self.in_features}')
        for k, shape in expect.items():
            if tuple(params[k].shape) != shape:
                raise ValueError(f'{self.name}: FlatQuant {k} has shape {tuple(params[k].shape)}, expected {shape}')
            v = params[k].to(device=self.weight.device, dtype=torch.float32)
            if not torch.isfinite(v).all():
                raise ValueError(f'{self.name}: non-finite FlatQuant {k}')
            setattr(self, f'fq_{k}', v)
        self._fq_cast = None
        self._frozen_qwH_cache = None

    @property
    def quantize_fn(self):
        if self._quantize_fn is None:
            self._quantize_fn = _quantize_fn_by_precision(self.spec.precision)
        return self._quantize_fn

    def forward(self, x):
        if self._calib_mode == 'normal':
            return fwdwalo_fns.FwdWaloFn.apply(x, self.weight, self)
        if self._calib_mode == 'accumulate':
            self._accumulate_calibration(x)
        return torch.nn.functional.linear(x, self.weight)
