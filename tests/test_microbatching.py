import torch

from train import _iter_microbatches, _microbatch_weights


def _batch(n, seq=4):
    return {
        'input_ids': torch.zeros(n, seq, dtype=torch.long),
        'attention_mask': torch.ones(n, seq, dtype=torch.long),
        'labels': torch.zeros(n, seq, dtype=torch.long),
    }


def test_even_split_gives_uniform_weights():
    micros = list(_iter_microbatches(_batch(64), 16))
    assert [m['input_ids'].shape[0] for m in micros] == [16, 16, 16, 16]
    assert _microbatch_weights(micros) == [0.25] * 4


def test_uneven_split_weights_by_sample_share():
    micros = list(_iter_microbatches(_batch(40), 16))
    assert [m['input_ids'].shape[0] for m in micros] == [16, 16, 8]
    weights = _microbatch_weights(micros)
    assert weights == [16 / 40, 16 / 40, 8 / 40]
    assert abs(sum(weights) - 1.0) < 1e-12


def test_single_microbatch_when_batch_fits():
    micros = list(_iter_microbatches(_batch(8), 16))
    assert len(micros) == 1 and micros[0]['input_ids'].shape[0] == 8
    assert _microbatch_weights(micros) == [1.0]


def test_weighted_accumulation_matches_full_batch_mean():
    # Per-sample losses; the step loss must be the mean over all 40 samples
    # regardless of how the batch is chunked.
    torch.manual_seed(0)
    per_sample = torch.randn(40)
    micros = list(_iter_microbatches({'input_ids': torch.arange(40).unsqueeze(1)}, 16))
    weights = _microbatch_weights(micros)
    acc = sum(per_sample[m['input_ids'][:, 0]].mean() * w for m, w in zip(micros, weights))
    torch.testing.assert_close(acc, per_sample.mean())
    naive = sum(per_sample[m['input_ids'][:, 0]].mean() / len(micros) for m in micros)
    assert not torch.allclose(naive, per_sample.mean())
