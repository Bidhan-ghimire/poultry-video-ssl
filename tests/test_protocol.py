import math
import zipfile

import numpy as np
import pytest
import torch

from poultry.engine import ordered_map
from poultry.jepa import masks_for, ssl_loss
from poultry.media import (BUDGETS, DATA, SITES, Slice, audit, chicken_clip, manifest,
                           recordings, schedule, split)
from poultry.prepare import plans
from poultry.probes import fit, metrics
from poultry.study import key, summarize


def test_slice_bounds(tmp_path):
    p = tmp_path / "archive"
    p.write_bytes(b"junk012345tail")
    with Slice(p, 4, 6) as f:
        assert f.read(2) == b"01"
        assert f.seek(-2, 2) == 4
        assert f.read(20) == b"45"
        assert f.read() == b""
        f.seek(0)
        assert f.read() == b"012345"
        with pytest.raises(ValueError):
            f.seek(-1)


def test_preplanned_windows_and_order():
    ids = list(range(223))
    w = schedule(ids, 223, 234)
    assert sorted(i.source for i in w) == ids
    assert schedule(ids, 12, 234) == w[:12]
    assert schedule(ids, 12, 235) != w[:12]
    assert all(0 <= i.seconds < 597 and i.x+i.size <= 2688 and i.y+i.size <= 1520 for i in w)
    for workers in (0, 1, 4):
        assert list(ordered_map(lambda x: x.source, w, workers)) == [i.source for i in w]


def test_split_groups_and_independence_from_labels():
    rows = manifest()
    assert len(rows) == len({r["clip"] for r in rows}) == 15250
    assert {r["paper_farm"] for r in rows if r["test_site_group"] == "JARTU"} == {"F01", "F05"}
    ids = list(range(len(rows)))
    folds = plans(rows, ids)
    assert sorted(i for site in SITES for i in folds[site+"-234"]["test"]) == ids
    shuffled = [dict(r, **{"class": "unknown"}) for r in rows]
    for budget in BUDGETS:
        train, test = split(rows, ids, "F04", 235, budget)
        assert split(shuffled, ids, "F04", 235, budget) == (train, test)
        assert all(rows[i]["test_site_group"] != "F04" for i in train)
        assert all(rows[i]["test_site_group"] == "F04" for i in test)
        assert not set(train).intersection(test)


def test_masks_are_repeatable_and_disjoint():
    a, b = masks_for(2, 2, 234), masks_for(2, 2, 234)
    for (visible, hidden), (v2, h2) in zip(a, b):
        assert len(visible) == len(hidden) == 2
        for x, y, xx, yy in zip(visible, hidden, v2, h2):
            assert torch.equal(x, xx) and torch.equal(y, yy)
            assert x.size(1) and y.size(1)
            for i in range(2):
                assert not set(x[i].tolist()).intersection(y[i].tolist())
                assert 0 <= x[i].min() and y[i].max() < 1568


def test_ssl_uses_only_hidden_targets_and_has_no_teacher_gradient():
    class Student(torch.nn.Linear):
        def forward(self, x, masks):
            return super().forward(x[:, masks[0], :])

    class Predictor(torch.nn.Linear):
        def forward(self, context, target, src, dst, mask_index):
            assert target is None
            return super().forward(context)
    student = Student(2, 2, bias=False)
    teacher = torch.nn.Linear(2, 2, bias=False)
    pred = Predictor(2, 2, bias=False)
    with torch.no_grad():
        for m in [student, teacher, pred]:
            m.weight.copy_(torch.eye(2))
    example = torch.tensor([[[2., 3.], [1., -1.]]])
    vis, hid = [torch.tensor([[0]])], [torch.tensor([[1]])]
    loss = ssl_loss(student, teacher, pred, example, (vis, hid))
    assert math.isclose(loss.item(), 2.5)
    loss.backward()
    assert teacher.weight.grad is None
    assert student.weight.grad.abs().sum() > 0 and pred.weight.grad.abs().sum() > 0


def test_absent_class_and_site_barrier():
    result = metrics([0, 0, 1], [0, 2, 1], ["a", "b", "c"])
    assert result["recall"]["c"] is None
    assert result["false_positives"]["c"] == 1
    assert result["macro_f1"] == pytest.approx((2/3 + 1)/2)
    rows = [{"test_site_group": "F02"}, {"test_site_group": "F02"}]
    with pytest.raises(ValueError, match="Sites overlap"):
        fit(None, [], rows, [0], [1], seed=1)


def test_savings_at_common_target():
    rows = [{"class": "a"}, {"class": "b"}] * len(SITES)
    results = {"A": {}, "B": {}}
    for j, site in enumerate(SITES):
        for pct in (10, 100):
            for arm in results:
                good = arm == "B" or pct == 100
                results[arm][key(site, 1, pct)] = dict(
                    train_indices=[20], test_indices=[2*j, 2*j+1], predictions=[0, int(good)],
                    macro_f1=1.0 if good else 1/3, train=1, evaluation=2)
    summary = summarize(results, rows, [1], [10, 100], 1.0)
    assert summary["minimum_budget"] == {"A": 100, "B": 10}
    assert summary["relative_label_reduction_pct"] == 90
    assert summary["primary_mean_site_delta_pp"] == pytest.approx(200/3)


@pytest.mark.skipif(not (DATA / "ChickenAct/ChickenAct.zip").is_file(), reason="requires local archives")
def test_real_archives():
    rows = manifest()
    keep, report = audit(rows)
    assert len(keep) == 15235
    assert len(report["duplicates"]) == 14
    assert sum(x["conflict"] for x in report["duplicates"]) == 1
    with zipfile.ZipFile(DATA / "ChickenAct/ChickenAct.zip") as z:
        short = min((i for i in keep if rows[i]["test_site_group"] == "F03"),
                    key=lambda i: int(rows[i]["frames"]))
        clip = chicken_clip(z.read(rows[short]["clip"]))
        assert clip.shape == (16, 224, 224, 3)
        assert np.array_equal(clip[0], clip[1])
    if (DATA / "BigBroiler").exists():
        assert len(recordings()) == 223
