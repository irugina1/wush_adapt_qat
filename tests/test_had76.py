import torch

from qllmt.functional.hadamard import dense_hadamard, get_had68, get_had76, hadamard_factor


def test_had76_is_exact_hadamard():
    H = get_had76()
    assert H.shape == (76, 76)
    assert set(H.unique().tolist()) == {-1.0, 1.0}
    assert torch.equal(H @ H.T, 76.0 * torch.eye(76))


def test_qwen3_dims_have_factors():
    # Qwen3-4B in_features: q/k/v/gate/up 2560, o 4096, down 9728 (= 76 x 128,
    # the size get_had76 exists for).
    assert hadamard_factor(2560) == 40
    assert hadamard_factor(4096) == 1
    assert hadamard_factor(9728) == 76


def test_dense_hadamard_76_orthonormal():
    M = dense_hadamard(76)
    assert torch.allclose(M @ M.T, torch.eye(76), atol=1e-5)


def test_had68_is_exact_hadamard():
    H = get_had68()
    assert H.shape == (68, 68)
    assert set(H.unique().tolist()) == {-1.0, 1.0}
    assert torch.equal(H @ H.T, 68.0 * torch.eye(68))


def test_qwen3_14b_dims_have_factors():
    # Qwen3-14B in_features: q/k/v/gate/up/o 5120, down 17408 (= 68 x 256, the
    # size get_had68 exists for).
    assert hadamard_factor(5120) == 40
    assert hadamard_factor(17408) == 68
    M = dense_hadamard(68)
    assert torch.allclose(M @ M.T, torch.eye(68), atol=1e-5)
