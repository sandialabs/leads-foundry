import pytest
import torch

from leads_foundry.utils.batch import select


def test_dict_key():
    f = torch.zeros(2, 1, 4, 4)
    assert select({"forcing": f, "solution": f + 1}, "forcing") is f


def test_tuple_index():
    x, y = torch.zeros(2), torch.ones(2)
    assert select([x, y], 0) is x
    assert select((x, y), 1) is y


def test_nested_path():
    p, xx, t, u, v = (torch.full((1,), float(i)) for i in range(5))
    batch = [[p, xx, t, u], v]
    assert select(batch, [0, 3]) is u
    assert select(batch, 0) == [p, xx, t, u]


def test_multiple_fields_returns_tuple():
    p, xx, t, u, v = (torch.full((1,), float(i)) for i in range(5))
    batch = [[p, xx, t, u], v]
    out = select(batch, [[0, 0], [0, 3], [1]])
    assert isinstance(out, tuple) and len(out) == 3
    assert out[0] is p and out[1] is u and out[2] is v


def test_mixed_dict_and_index():
    f = torch.zeros(1)
    assert select({"pair": (f, None)}, ["pair", 0]) is f


def test_missing_key_message_describes_batch():
    with pytest.raises(KeyError, match=r"'forcing'.*list of length 2"):
        select([torch.zeros(1), torch.zeros(1)], "forcing")
    with pytest.raises(KeyError, match=r"keys \['forcing', 'solution'\]"):
        select({"forcing": 1, "solution": 2}, "input")


def test_empty_spec_rejected():
    with pytest.raises(ValueError):
        select({"a": 1}, [])
