import csv
from copy import deepcopy

import numpy as np
import pytest
import torch

from poultry.grouped import DrawCache, FeatureRows
from poultry.media import BUDGETS, SITES, manifest, split
from poultry.study import key
from poultry.study_report import export_tables, paired_conditions
from poultry.verify_training import compare_steps, same


def test_direct_feature_reads_match_mapped_storage(tmp_path):
    src = np.arange(37*7*3, dtype=np.uint16).reshape(37, 7, 3)
    path = tmp_path/"features.npy"
    np.save(path, src)
    data = np.load(path, mmap_mode="r")
    with FeatureRows(data) as disk:
        for positions in ([31], [1, 2, 5, 6, 7, 12, 25, 0, 8], [1, 3, 1], list(range(37)), []):
            assert np.array_equal(disk[positions], src[positions])
        with pytest.raises(IndexError):
            disk[[37]]
        with pytest.raises(IndexError):
            disk[[-1]]
        cache = DrawCache(disk, {i: i for i in range(37)}, [5, 1, 3, 0, 4, 8],
                          device="cpu", gpu_bytes=84, host_bytes=84)
        cache.check()
        order = [0, 5, 8, 1]
        assert np.array_equal(cache(order).view(torch.uint16).numpy(), src[order])


@pytest.mark.parametrize("fast,host", [(0, 0), (0, 2), (2, 0), (2, 3), (6, 0), (0, 6)])
def test_staging_preserves_bytes_and_order(fast, host):
    rng = np.random.default_rng(27)
    data = rng.integers(0, 65536, (9, 5, 3), dtype=np.uint16)
    lookup = {10+i: j for i, j in enumerate([8, 3, 5, 2, 1, 6, 0, 4, 7])}
    train = [13, 17, 10, 18, 11, 15]
    size = data[0].nbytes
    cache = DrawCache(data, lookup, train, device="cpu", gpu_bytes=fast*size, host_bytes=host*size)
    cache.check()
    for ids in (train, train[::-1], [11, 10, 18, 15, 11], [17]):
        expected = data[[lookup[i] for i in ids]]
        assert np.array_equal(cache(ids).view(torch.uint16).numpy(), expected)
    with pytest.raises(KeyError):
        cache([12])


def test_grouped_draws_equal_single_budget_splits():
    rows = manifest()
    ids = list(range(len(rows)))
    for site in SITES:
        train, test = split(rows, ids, site, 234, 100)
        for pct in BUDGETS:
            prefix = train[:round(len(train)*pct/100)]
            assert split(rows, ids, site, 234, pct) == (prefix, test)


def test_training_verification_detects_delta_and_missing_step():
    step = dict(clip_count=2, update_sha256="x", loss=0.4, grad_norm=0.2, update_norm=0.01)
    history = [dict(inputs_sha256="m", steps=[step])]
    other = deepcopy(history)
    assert compare_steps(history, other)["equal_sample_updates"]
    other[0]["steps"][0].update(update_sha256="changed", loss=0.5)
    result = compare_steps(history, other)
    assert not result["equal_sample_updates"]
    assert result["max_loss_delta"] == pytest.approx(0.1)
    other[0]["steps"].clear()
    with pytest.raises(ValueError):
        compare_steps(history, other)
    state = {"params": [torch.arange(3), {"step": 12}]}
    assert same(state, deepcopy(state))
    assert not same(state, {"params": [torch.arange(3)+1, {"step": 12}]})


def test_paired_profiles_require_same_initialization_and_order():
    one = {"profile": [dict(initial_head_sha256="a", order_sha256="b")]}
    assert paired_conditions(one, deepcopy(one))
    for name in one["profile"][0]:
        other = deepcopy(one)
        other["profile"][0][name] = "mismatch"
        assert not paired_conditions(one, other)


def test_public_tables_keep_absent_class_recall_empty(tmp_path):
    results, missing = {"A": {}, "B": {}}, {}
    seeds = (1, 2, 3)
    for site in SITES:
        for seed in seeds:
            name = key(site, seed, 10)
            missing[name] = ["b"]
            for arm in results:
                results[arm][name] = dict(train=20, evaluation=2, macro_f1=2/3,
                                          confusion=[[1, 1], [0, 0]])
    export_tables(tmp_path, results, seeds, [10], ["a", "b"], missing)
    with (tmp_path/"class-recall.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2*(len(SITES)+1)
    assert rows[1]["original_recall"] == ""
    assert float(rows[1]["adapted_mean_false_positives"]) == 1
    assert rows[-1]["held_out"] == "pooled"
    assert float(rows[-1]["adapted_mean_false_positives"]) == len(SITES)
