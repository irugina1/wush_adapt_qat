import pytest

from eval import is_correct_lenient, is_correct_original


@pytest.mark.parametrize('pred,label,original,lenient', [
    # clean #### answers agree under both rules
    ('Step... #### 18', 'Natalia sold ... #### 18', True, True),
    ('#### 17', '#### 18', False, False),
    # dangling chat-template token (not a special token for base Llama-3)
    ('#### 18<|im_end|>', '#### 18', False, True),
    # formatting differences only the lenient rule forgives
    ('#### $18', '#### 18', False, True),
    ('#### 1,750', '#### 1750', False, True),
    # lenient takes the LAST number when there is no ####
    ('so the answer is 3 + 4 = 7', '#### 7', False, True),
])
def test_gsm8k(pred, label, original, lenient):
    assert is_correct_original(pred, label, 'gsm8k') is original
    assert is_correct_lenient(pred, label, 'gsm8k') is lenient


def test_viggo_rules_mostly_agree():
    label = 'inform(name[Halo], genres[shooter, action], platforms[PC])'
    # attribute order does not matter under either rule (both sort)
    pred = 'inform(genres[shooter, action], name[Halo], platforms[PC])'
    assert is_correct_original(pred, label, 'viggo') is True
    assert is_correct_lenient(pred, label, 'viggo') is True
    # wrong function name fails both
    assert is_correct_original('request(name[Halo])', 'inform(name[Halo])', 'viggo') is False
    assert is_correct_lenient('request(name[Halo])', 'inform(name[Halo])', 'viggo') is False
    # the lenient parser requires well-formed 'fn(...)'; the original rule only
    # strips parens at the ends, so a truncated prediction can still pass it
    truncated = 'inform(genres[shooter, action], name[Halo], platforms[PC]'
    assert is_correct_original(truncated, label, 'viggo') is True
    assert is_correct_lenient(truncated, label, 'viggo') is False


def test_sql_normalization():
    label = 'SELECT name FROM t WHERE id = 1'
    assert is_correct_original(label, label, 'sql') is True
    assert is_correct_original('select name from t where id = 1', label, 'sql') is False
    assert is_correct_lenient('select   name FROM t\nWHERE id = 1', label, 'sql') is True
    assert is_correct_lenient('SELECT id FROM t', label, 'sql') is False
