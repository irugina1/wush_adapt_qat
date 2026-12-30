"""_merge_microbatches (WUSH calibration): loader microbatches concatenated
along the batch dim, padded to the longest sequence on the batches' own
padding side, with the right fill per key. CPU-only."""
import torch

from train import _merge_microbatches


def _mb(lengths, L, left=False, pad_id=7):
    B = len(lengths)
    ids = torch.full((B, L), pad_id); mask = torch.zeros(B, L, dtype=torch.long); lab = torch.full((B, L), -100)
    for i, n in enumerate(lengths):
        sl = slice(L - n, L) if left else slice(0, n)
        ids[i, sl] = torch.arange(1, n + 1); mask[i, sl] = 1; lab[i, sl] = torch.arange(1, n + 1)
    return {'input_ids': ids, 'attention_mask': mask, 'labels': lab}


def _check(left):
    a, b = _mb([3, 5], 5, left), _mb([2], 2, left)
    out = _merge_microbatches([a, b], pad_token_id=7)
    assert out['input_ids'].shape == (3, 5) and out['labels'].shape == (3, 5)
    assert out['attention_mask'].sum() == 3 + 5 + 2
    # real tokens preserved, padding filled per key
    real = out['attention_mask'].bool()
    assert torch.equal(out['input_ids'][real], torch.cat([a['input_ids'][a['attention_mask'].bool()],
                                                          b['input_ids'][b['attention_mask'].bool()]]))
    assert (out['input_ids'][~real] == 7).all() and (out['labels'][~real] == -100).all()
    # padding side preserved: the short sequence's real tokens sit at the expected end
    row = out['attention_mask'][2]
    assert (row[-2:] == 1).all() if left else (row[:2] == 1).all()


def test_merge_right_padded():
    _check(left=False)


def test_merge_left_padded():
    _check(left=True)


def test_merge_single_is_identity():
    a = _mb([3], 3)
    assert _merge_microbatches([a], pad_token_id=7) is a


def test_rebatch_by_length_preserves_tokens_and_minimizes_padding():
    from train import _rebatch_by_length
    a, b = _mb([3, 9, 2, 7], 9), _mb([5, 5, 1, 8], 8)          # two right-padded loader batches
    out = _rebatch_by_length([a, b], size=4, pad_token_id=7)
    assert len(out) == 2
    # same multiset of real tokens
    def real_rows(ms):
        return sorted(tuple(m['input_ids'][i][m['attention_mask'][i].bool()].tolist())
                      for m in ms for i in range(m['input_ids'].shape[0]))
    assert real_rows(out) == real_rows([a, b])
    # sorted by length: first bucket holds the 4 shortest, padded only to its longest (5)
    lens = [sorted(m['attention_mask'].sum(1).tolist()) for m in out]
    assert lens[0] == [1, 2, 3, 5] and lens[1] == [5, 7, 8, 9]
    assert out[0]['input_ids'].shape[1] == 5 and out[1]['input_ids'].shape[1] == 9
    assert (out[0]['labels'][~out[0]['attention_mask'].bool()] == -100).all()


def test_rebatch_left_padded_trims_span():
    from train import _rebatch_by_length
    a = _mb([2, 6], 6, left=True)
    out = _rebatch_by_length([a], size=2, pad_token_id=7)
    assert out[0]['input_ids'].shape == (2, 6) and out[0]['attention_mask'].sum() == 8
    # the short sequence's real tokens are intact
    row = out[0]['input_ids'][0][out[0]['attention_mask'][0].bool()].tolist()
    assert row == [1, 2]


def test_trim_to_real_span_multirow_and_no_pad():
    """The training-loop trim (2026-09-16): all-padding columns at either end
    are dropped for multi-row microbatches too; a mask with no padding is a
    no-op; scalars pass through."""
    import torch
    from train import _trim_to_real_span
    ids = torch.arange(10).view(2, 5)
    left = {'attention_mask': torch.tensor([[0, 0, 1, 1, 1], [0, 1, 1, 1, 1]]),
            'input_ids': ids, 'labels': ids.clone(), 'scalar': torch.tensor(3)}
    out = _trim_to_real_span(left)
    assert out['input_ids'].tolist() == [[1, 2, 3, 4], [6, 7, 8, 9]]
    assert out['attention_mask'].tolist() == [[0, 1, 1, 1], [1, 1, 1, 1]]
    assert out['scalar'].item() == 3
    right = {'attention_mask': torch.tensor([[1, 1, 1, 0, 0]]), 'input_ids': ids[:1]}
    assert _trim_to_real_span(right)['input_ids'].tolist() == [[0, 1, 2]]
    full = {'attention_mask': torch.ones(2, 5, dtype=torch.long), 'input_ids': ids}
    assert _trim_to_real_span(full) is full
