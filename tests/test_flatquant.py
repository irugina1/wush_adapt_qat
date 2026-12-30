"""FlatQuant baseline kernel (fwdwalo_FLATQUANT_*) and its calibration
(qllmt/nn/flatquant.py)."""
import pytest
import torch

from qllmt.nn import flatquant as fq
from qllmt.nn.walo_linear import WaloLinear, parse_kernel_name
from qllmt.nn.walo_sidecar import (
    collect_transforms,
    load_and_restore_sidecar,
    save_hadamard_config,
    save_sidecar,
    validate_sidecar_coverage,
)
from qllmt.nn.wrapping_utils import wrap_model

KERNEL = 'fwdwalo_FLATQUANT_int3g128'
C, D = 256, 512     # in / out


def _params(n_in, n_out, n1, n2, seed=0, clip=True):
    g = torch.Generator().manual_seed(seed)
    t = fq.FlatTransform(n1, n2, g, diag_init=torch.rand(n_in, generator=g) + 0.5)
    with torch.no_grad():   # move away from orthogonal: a general invertible map
        t.f1.d.mul_(torch.rand(n1, generator=g) + 0.5)
        t.f2.d.mul_(torch.rand(n2, generator=g) + 0.5)
    p = t.export()
    p['wclip'] = (torch.rand(n_out, generator=g) * 0.3 + 0.7) if clip else torch.ones(n_out)
    p['aclip'] = torch.tensor(0.9 if clip else 1.0)
    return p


def test_parse():
    s = parse_kernel_name(KERNEL)
    assert s.is_flatquant and s.needs_sidecar and not s.caches_transforms and not s.is_wush
    with pytest.raises(ValueError, match='int<B>g<N>'):
        parse_kernel_name('fwdwalo_FLATQUANT_nvfp')
    with pytest.raises(ValueError, match='_fixed'):
        parse_kernel_name('fwdwalo_FLATQUANT_fixed_int3g128')


def test_decompose_dim():
    assert fq.get_decompose_dim(4096) == (64, 64)
    assert fq.get_decompose_dim(14336) == (112, 128)
    assert fq.get_decompose_dim(2560) == (40, 64)
    assert fq.get_decompose_dim(9728) == (76, 128)


def test_kron_apply_matches_kron():
    torch.manual_seed(0)
    A, B, x = torch.randn(4, 4), torch.randn(8, 8), torch.randn(5, 32)
    torch.testing.assert_close(fq.kron_apply(x, A, B), x @ torch.kron(A, B))
    torch.testing.assert_close(fq.kron_apply_t(x, A, B), x @ torch.kron(A, B).t())


def test_export_inverse():
    p = _params(C, D, 16, 16)
    T = torch.kron(p['A1'].double(), p['A2'].double())
    Ti = torch.kron(p['A1i'].double(), p['A2i'].double())
    torch.testing.assert_close(T @ Ti.t(), torch.eye(C, dtype=torch.float64), atol=1e-5, rtol=0)


def _layer(params):
    torch.manual_seed(1)
    lin = torch.nn.Linear(C, D, bias=False, dtype=torch.bfloat16)
    m = WaloLinear.from_unquantized(lin, name='l', hq_config={'kernel': KERNEL})
    if params is not None:
        m.set_flatquant(params)
    return m


def test_unloaded_forward_raises():
    m = _layer(None)
    with pytest.raises(RuntimeError, match='flatquant_path'):
        m(torch.randn(2, C, dtype=torch.bfloat16))


@pytest.mark.parametrize('clip', [False, True])
def test_forward_backward_match_reference(clip):
    """y = Q(x T) Q(W M)^T with T = D(A1(x)A2), M = D^-1(A1i(x)A2i), STE backward."""
    p = _params(C, D, 16, 16, clip=clip)
    m = _layer(p)
    x = torch.randn(3, 7, C, dtype=torch.bfloat16, requires_grad=True)
    y = m(x)
    ey = torch.randn_like(y)
    y.backward(ey)

    T = torch.diag(p['s']) @ torch.kron(p['A1'], p['A2'])
    M = torch.diag(1 / p['s']) @ torch.kron(p['A1i'], p['A2i'])
    rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()
    # the bf16 transforms match the fp32 matrices to bf16 rounding
    assert rel(fq.transform_x(m, x.detach().reshape(-1, C)), x.detach().float().reshape(-1, C) @ T) < 1e-2
    assert rel(fq.transform_w(m, m.weight.detach()), m.weight.detach().float() @ M) < 1e-2

    # forward on the same bf16 transformed operands (an fp32 transform would
    # flip INT3 codes near rounding boundaries): exact up to the matmul
    xt = fq.transform_x(m, x.detach().reshape(-1, C))
    wt = fq.transform_w(m, m.weight.detach())
    yq = fq.clipped_int_group_quant(xt, 128, 3, p['aclip']) @ \
        fq.clipped_int_group_quant(wt, 128, 3, p['wclip']).t()
    torch.testing.assert_close(y.reshape(-1, D), yq)

    # backward = autograd of the STE reference with the fp32 matrices
    xr = x.detach().float().requires_grad_(True)
    wr = m.weight.detach().float().requires_grad_(True)
    qx = fq.clipped_int_group_quant(xt, 128, 3, p['aclip']).float()
    qw = fq.clipped_int_group_quant(wt, 128, 3, p['wclip']).float()
    xT, wM = xr.reshape(-1, C) @ T, wr @ M
    yr = (xT + (qx - xT).detach()) @ (wM + (qw - wM).detach()).t()
    yr.backward(ey.float().reshape(-1, D))
    assert rel(x.grad.reshape(-1, C), xr.grad.reshape(-1, C)) < 1e-2
    assert rel(m.weight.grad, wr.grad) < 1e-2


def test_identity_transform_equals_plain_int_kernel():
    """s = 1, A = I, clips = 1: exactly the fwdwalo_I kernel."""
    p = {'s': torch.ones(C), 'A1': torch.eye(16), 'A2': torch.eye(16), 'A1i': torch.eye(16),
         'A2i': torch.eye(16), 'wclip': torch.ones(D), 'aclip': torch.tensor(1.0)}
    m = _layer(p)
    ref = WaloLinear.from_unquantized(torch.nn.Linear(C, D, bias=False, dtype=torch.bfloat16),
                                      name='r', hq_config={'kernel': 'fwdwalo_I_int3g128'})
    ref.weight.data.copy_(m.weight.data)
    x = torch.randn(4, C, dtype=torch.bfloat16)
    torch.testing.assert_close(m(x), ref(x), atol=0, rtol=0)


def test_eval_weight_cache_and_dtype_cast():
    m = _layer(_params(C, D, 16, 16))
    m.eval()
    x = torch.randn(4, C, dtype=torch.bfloat16)
    a = m(x)
    assert m._frozen_qwH_cache is not None
    torch.testing.assert_close(m(x), a, atol=0, rtol=0)
    m.to(torch.bfloat16)
    assert m.fq_A1.dtype == torch.float32 and m.fq_s.dtype == torch.float32


class Mlp(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up = torch.nn.Linear(C, D, bias=False, dtype=torch.bfloat16)
        self.down = torch.nn.Linear(D, C, bias=False, dtype=torch.bfloat16)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)))


def test_sidecar_roundtrip(tmp_path):
    torch.manual_seed(0)
    model = Mlp()
    wrap_model(model, config={'kernel': KERNEL}, exceptions=[])
    with pytest.raises(FileNotFoundError):
        validate_sidecar_coverage(model, None, 'x')
    model.up.set_flatquant(_params(C, D, 16, 16, seed=1))
    model.down.set_flatquant(_params(D, C, 16, 32, seed=2))
    x = torch.randn(3, C, dtype=torch.bfloat16)
    y = model(x)
    save_hadamard_config(tmp_path, {'kernel': KERNEL})
    save_sidecar(tmp_path, collect_transforms(model))

    torch.manual_seed(0)
    model2 = Mlp()
    wrap_model(model2, config={'kernel': KERNEL}, exceptions=[])
    assert load_and_restore_sidecar(model2, tmp_path) == 2
    torch.testing.assert_close(model2(x), y, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='calibration uses CUDA autocast')
def test_calibrate_tiny_qwen3_block_reduces_error():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    cfg = Qwen3Config(hidden_size=256, intermediate_size=512, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=64,
                      vocab_size=128, max_position_embeddings=256)
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(cfg).to('cuda', torch.bfloat16).eval()
    captured = {}

    def hook(mod, a, kw):
        captured['x'] = (a[0] if a else kw['hidden_states']).detach()
        captured['kw'] = {k: v for k, v in kw.items() if k not in ('hidden_states', 'past_key_value')}
    h = model.model.layers[0].register_forward_pre_hook(hook, with_kwargs=True)
    ids = torch.randint(0, 128, (8, 128), device='cuda')
    with torch.no_grad():
        model(input_ids=ids[:4], use_cache=False)
    h.remove()
    x = torch.cat([captured['x'], captured['x'].flip(1)])   # 8 samples, kwargs valid for bsz 4
    block = model.model.layers[0]
    groups = fq.qwen_block_groups(block, 4, 64)
    assert groups[1][1] == (4, 64)
    res = fq.calibrate_block(block, x, captured['kw'], groups=groups, group_size=64, qmax=3,
                             epochs=3, batch_size=4)
    assert set(res) == {p for paths, _ in groups for p in paths}
    assert block.self_attn.q_proj.__class__ is torch.nn.Linear   # restored
    assert next(block.parameters()).dtype == torch.bfloat16
    # q/k/v share one transform, own clips
    torch.testing.assert_close(res['self_attn.q_proj']['A1'], res['self_attn.v_proj']['A1'])
    assert res['self_attn.q_proj']['wclip'].shape == (256,)
    # calibration must beat the untransformed quantized block it started from
    mse = res['self_attn.q_proj']['mse']          # [identity, rotation, flatquant]
    assert mse[2] < mse[0] and mse[2] < mse[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='calibration uses CUDA autocast')
def test_calibrate_no_clip_exports_unit_ratios():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    cfg = Qwen3Config(hidden_size=256, intermediate_size=512, num_hidden_layers=1, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=64, vocab_size=128, max_position_embeddings=256)
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(cfg).to('cuda', torch.bfloat16).eval()
    cap = {}

    def hook(mod, a, kw):
        cap['x'] = (a[0] if a else kw['hidden_states']).detach()
        cap['kw'] = {k: v for k, v in kw.items() if k not in ('hidden_states', 'past_key_value')}
    h = model.model.layers[0].register_forward_pre_hook(hook, with_kwargs=True)
    with torch.no_grad():
        model(input_ids=torch.randint(0, 128, (4, 128), device='cuda'), use_cache=False)
    h.remove()
    block = model.model.layers[0]
    res = fq.calibrate_block(block, cap['x'], cap['kw'], groups=fq.qwen_block_groups(block, 4, 64),
                             group_size=64, qmax=3, epochs=2, batch_size=4, learn_clip=False)
    for e in res.values():
        assert torch.equal(e['wclip'], torch.ones_like(e['wclip'])) and float(e['aclip']) == 1.0
    mse = res['self_attn.q_proj']['mse']
    assert mse[2] < mse[0]


# ------------------------------------------------ TWIST + learned clipping (_clip)
def _wush_layer(kernel, gs=128):
    torch.manual_seed(1)
    lin = torch.nn.Linear(C, D, bias=False, dtype=torch.bfloat16)
    m = WaloLinear.from_unquantized(lin, name='l', hq_config={'kernel': kernel})
    g = torch.Generator().manual_seed(3)
    T_x = torch.stack([torch.linalg.qr(torch.randn(gs, gs, generator=g))[0] * 1.3 for _ in range(C // gs)])
    m.T_x, m.T_w = T_x, torch.linalg.inv(T_x).transpose(-2, -1).contiguous()
    return m


def test_clip_flag_parse():
    s = parse_kernel_name('fwdwalo_WUSHG128_fixed_clip_int3g128')
    assert s.clip and s.uses_clip and s.caches_transforms and s.needs_sidecar and not s.is_flatquant
    for bad in ('fwdwalo_WUSHG128_clip_int3g128', 'fwdwalo_H_clip_int3g128', 'fwdwalo_WUSHG128_fixed_clip_nvfp'):
        with pytest.raises(ValueError, match='_clip'):
            parse_kernel_name(bad)


def test_clip_kernel_unit_ratios_equal_plain_wush_and_clip_changes_output():
    plain = _wush_layer('fwdwalo_WUSHG128_fixed_int3g128')
    clip = _wush_layer('fwdwalo_WUSHG128_fixed_clip_int3g128')
    x = torch.randn(5, C, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match='no clip ratios'):
        clip(x)
    clip.set_clip(torch.ones(D), torch.tensor(1.0))
    torch.testing.assert_close(clip(x), plain(x), atol=0, rtol=0)
    clip.set_clip(torch.full((D,), 0.8), torch.tensor(0.7))
    assert not torch.equal(clip(x), plain(x))


def test_clip_sidecar_roundtrip(tmp_path):
    m = _wush_layer('fwdwalo_WUSHG128_fixed_clip_int3g128')
    m.set_clip(torch.rand(D) * 0.5 + 0.5, torch.tensor(0.8))
    model = torch.nn.Sequential(m)
    save_sidecar(tmp_path, collect_transforms(model))
    m2 = WaloLinear.from_unquantized(torch.nn.Linear(C, D, bias=False, dtype=torch.bfloat16), name='l',
                                     hq_config={'kernel': 'fwdwalo_WUSHG128_fixed_clip_int3g128'})
    m2.weight.data.copy_(m.weight.data)
    model2 = torch.nn.Sequential(m2)
    assert load_and_restore_sidecar(model2, tmp_path) == 1
    x = torch.randn(3, C, dtype=torch.bfloat16)
    torch.testing.assert_close(model2(x), model(x), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='calibration uses CUDA autocast')
def test_calibrate_block_clips_improves_on_fixed_transform():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    cfg = Qwen3Config(hidden_size=256, intermediate_size=512, num_hidden_layers=1, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=64, vocab_size=128, max_position_embeddings=256)
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(cfg).to('cuda', torch.bfloat16).eval()
    cap = {}

    def hook(mod, a, kw):
        cap['x'] = (a[0] if a else kw['hidden_states']).detach()
        cap['kw'] = {k: v for k, v in kw.items() if k not in ('hidden_states', 'past_key_value')}
    h = model.model.layers[0].register_forward_pre_hook(hook, with_kwargs=True)
    with torch.no_grad():
        model(input_ids=torch.randint(0, 128, (4, 128), device='cuda'), use_cache=False)
    h.remove()
    cap['x'] = torch.cat([cap['x'], cap['x'].flip(1)])   # 8 samples; kwargs valid for bsz 4
    block = model.model.layers[0]
    tr = {}
    for p in ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
              'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj'):
        n = fq._get(block, p).in_features
        q = torch.stack([torch.linalg.qr(torch.randn(64, 64))[0] for _ in range(n // 64)])
        tr[p] = (q, q.clone())     # orthogonal: T_w = inv(T_x)^T = T_x
    res = fq.calibrate_block_clips(block, cap['x'], cap['kw'], transforms=tr, group_size=64, qmax=3,
                                   epochs=3, batch_size=4)
    mse = res['self_attn.q_proj']['fq_mse']   # [identity, transform, transform + clip]
    assert mse[2] <= mse[1]                    # guaranteed by the best-epoch / fallback safeguard
    assert res['mlp.down_proj']['fq_wclip'].shape == (256,) and 0 < float(res['mlp.down_proj']['fq_aclip']) < 1
    assert block.self_attn.q_proj.__class__ is torch.nn.Linear


def test_calibrate_block_seqs_variable_lengths():
    """--seq_dir path: variable-length sequences, single process. Calibration
    must beat the rotation baseline, export unit clips, return the block's
    exact FP outputs as the next inputs, and leave the block restored."""
    from transformers import Qwen3Config, Qwen3ForCausalLM
    cfg = Qwen3Config(hidden_size=256, intermediate_size=512, num_hidden_layers=1, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=64, vocab_size=128, max_position_embeddings=512)
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(cfg).to('cuda', torch.bfloat16).eval()
    block, rotary = model.model.layers[0], model.model.rotary_emb

    def make_kwargs(x, exact=True):
        T = x.shape[1]
        pos = torch.arange(T, device=x.device)[None]
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()[None, None] if exact else None
        return {'position_embeddings': rotary(x.to(torch.bfloat16), pos), 'position_ids': pos,
                'cache_position': pos[0], 'attention_mask': mask, 'use_cache': False}
    with torch.no_grad():
        xs = [model.model.embed_tokens(torch.randint(0, 128, (1, T), device='cuda'))
              for T in (40, 300, 96, 200, 64, 128, 256, 80)]
        ref = [fq._block_out(block(x, **make_kwargs(x))) for x in xs]
        # the chain's exact=True call reproduces the model's own hidden states
        ids = torch.randint(0, 128, (1, 150), device='cuda')
        hs = model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
        x0 = model.model.embed_tokens(ids)
        # (1-layer model: HF's last hidden state is the final-norm output)
        assert torch.equal(model.model.norm(fq._block_out(block(x0, **make_kwargs(x0)))), hs[1])
    groups = fq.qwen_block_groups(block, 4, 64)
    res, nxt = fq.calibrate_block_seqs(block, xs, make_kwargs, groups=groups, group_size=64, qmax=3,
                                       epochs=3, n_eval=4)
    mse = res['self_attn.q_proj']['mse']             # [identity, rotation, flatquant] (driver adds fq_)
    assert mse[2] < mse[1] < mse[0]
    assert all(torch.equal(a, b) for a, b in zip(nxt, ref))
    assert torch.equal(res['mlp.down_proj']['wclip'], torch.ones(256)) and float(res['mlp.down_proj']['aclip']) == 1.0
    assert block.self_attn.q_proj.__class__ is torch.nn.Linear
    assert next(block.parameters()).dtype == torch.bfloat16
