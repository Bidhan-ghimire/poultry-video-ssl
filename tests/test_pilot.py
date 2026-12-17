import hashlib
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from poultry import adapt
from poultry.coverage import controls, timeline
from poultry.jepa import Adaptation
from poultry.media import Recording, balanced_pass
from poultry.pilot_report import check_controls, check_scores, differences, timing
from poultry.probes import metrics


def stub_sources(n=7):
    return [Recording(Path("ignored.zip"), f"{i:03}.mp4", 0, 1) for i in range(n)]


def test_stratification_and_matched_controls():
    recordings = stub_sources()
    first = {w.source: w.seconds for w in balanced_pass(recordings, 234, 0)}
    ordered = {r: [] for r in recordings}
    for epoch in range(128):
        new = balanced_pass(recordings, 234, epoch)
        old = balanced_pass(recordings, 234, epoch, 1)
        assert [replace(w, seconds=first[w.source]) for w in new] == old
        assert len({w.source for w in new}) == len(recordings)
        if epoch < 4:
            assert controls(new, epoch) == controls(old, epoch)
        for w in new:
            assert 0 <= w.seconds <= 596
            ordered[w.source].append(w.seconds)
    for k in (1, 2, 4, 8, 16, 32, 64, 128):
        for seq in ordered.values():
            assert sorted(int(t*k/600) for t in seq[:k]) == list(range(k))
    assert timeline(recordings, 8, 1)["distinct_windows"] == len(recordings)
    assert timeline(recordings, 8, 128)["distinct_windows"] == 8*len(recordings)
    assert timeline(recordings, 16, 128)["span_pct"] == pytest.approx(6.4)
    for n in (0, 3, 129):
        with pytest.raises(ValueError):
            balanced_pass(recordings, 234, 0, n)


def test_distinct_cap_reuses_only_temporal_positions():
    sources = stub_sources()
    positions = []
    for epoch in range(8):
        sequence = balanced_pass(sources, 13, epoch, 4)
        positions.append({w.source: w.seconds for w in sequence})
    assert positions[:4] == positions[4:]
    assert all(len({frame[s] for frame in positions}) == 4 for s in sources)


def miniature():
    class Student(nn.Linear):
        def forward(self, x, masks):
            y = super().forward(x)
            return y.gather(1, masks[..., None].expand(-1, -1, 4))

    class Predictor(nn.Linear):
        def forward(self, x, target, context, hidden, mask_index):
            assert target is None
            return super().forward(x)

    torch.manual_seed(7)
    m = Adaptation.__new__(Adaptation)
    m.device = "cpu"
    m.student = Student(3, 4)
    m.teacher = nn.Linear(3, 4).requires_grad_(False)
    m.predictor = Predictor(4, 4)
    m.momentum = 0.998
    m.params = list(m.student.parameters()) + list(m.predictor.parameters())
    m.opt = torch.optim.AdamW(m.params, lr=5e-6)
    m.online = [x.detach() for x in m.student.parameters()]
    m.targets = list(m.teacher.parameters())
    return m


@pytest.mark.parametrize("total", [8, 7, 1])
def test_matched_effective_batch_with_tail(total):
    one = miniature()
    clips = torch.randn(total, 4, 3)
    visible = torch.tensor([[0, 2], [0, 1]]).repeat(total, 1, 1)
    hidden = torch.tensor([[1, 3], [2, 3]]).repeat(total, 1, 1)
    masks = (list(visible.unbind(1)), list(hidden.unbind(1)))
    loss, grad = one.step_tensor(clips, masks, total)
    for micro in (2, 4):
        other = miniature()
        split_loss, split_grad = other.step_tensor(clips, masks, micro)
        torch.testing.assert_close(split_loss, loss)
        torch.testing.assert_close(split_grad, grad)
        for p, q in zip(one.params+one.targets, other.params+other.targets, strict=True):
            torch.testing.assert_close(p, q)
        assert all(other.opt.state[p]["step"] == 1 for p in other.params)


def test_paired_differences_use_the_seed_keys():
    result = differences({"234": 0.31, "235": 0.30}, {"235": 0.32, "234": 0.30})
    assert result["pp"] == pytest.approx({"234": 1, "235": -2})
    assert result["mean_pp"] == pytest.approx(-0.5)
    assert result["max_abs_pp"] == pytest.approx(2)
    with pytest.raises(ValueError):
        differences({"234": 0.4}, {"235": 0.4})


def test_savings_are_compared_to_baseline_spread():
    assert timing(41, 43, 39)["savings_above_spread"]
    assert not timing(41, 43, 41)["savings_above_spread"]
    assert timing(41, 43, 44)["saved_s"] == -2


def test_control_checks_require_common_start_then_separate_times():
    shared = dict(controls_sha256="first", inputs_sha256="common")
    a = dict(controls_sha256="next", inputs_sha256="new")
    b = dict(controls_sha256="next", inputs_sha256="repeat")
    check_controls([shared, a], [shared, b])
    with pytest.raises(ValueError):
        check_controls([shared, a], [shared, a])
    with pytest.raises(ValueError):
        check_controls([shared, a], [shared, dict(b, controls_sha256="mismatch")])


def test_development_report_verifies_draw_and_recomputes_f1():
    rows = [{"class": k} for k in ("a", "b", "a", "b")]
    pred = np.array([0, 1], dtype="<i8")
    measurement = dict(metrics(pred, pred, ["a", "b"]), predictions=pred.tolist(),
                       predictions_sha256=hashlib.sha256(pred.tobytes()).hexdigest())
    draws = {234: [0], 235: [1]}
    paired = {str(k): dict(measurement, train=v) for k, v in draws.items()}
    result = dict(dev=[2, 3], classifier={}, paired=paired, mean_f1=1, sd_f1=0)
    assert check_scores(result, {}, rows, draws, [2, 3]) == {"234": 1, "235": 1}
    with pytest.raises(ValueError):
        check_scores(result, {}, rows, {234: [1], 235: [0]}, [2, 3])
    paired["234"]["macro_f1"] = 0.5
    with pytest.raises(ValueError):
        check_scores(result, {}, rows, draws, [2, 3])


def test_grouped_passes_and_resume_keep_the_same_schedule(monkeypatch, tmp_path):
    sources = stub_sources(223)
    calls = []

    def epoch(model, data, seed, count, batch, workers, previous_end, verify, jobs):
        assert len(jobs) == count == 223 and batch == 2
        calls.append((seed, jobs))
        return dict(epoch_s=0, steps=[dict(clip_count=count, loss=0.5)]), time.perf_counter()

    def run(name, epochs, group, *extra):
        monkeypatch.setattr(sys, "argv", ["adapt", "--out", str(tmp_path/name), "--workers",
                            "4", "--epochs", str(epochs), "--clips-per-recording", str(group),
                            *extra])
        adapt.main()

    monkeypatch.setattr(adapt, "recordings", lambda: sources)
    monkeypatch.setattr(adapt, "check_weights", lambda: None)
    monkeypatch.setattr(adapt, "Adaptation", lambda lr, ema: miniature())
    monkeypatch.setattr(adapt, "deterministic", lambda seed: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(adapt, "train_epoch", epoch)
    run("grouped", 1, 4)
    grouped = calls.copy()
    calls.clear()
    run("resumed", 2, 1)
    run("resumed", 4, 1, "--resume")
    assert len(calls) == 4 and calls == grouped
    assert [s for s, _ in calls] == [234, 235, 236, 237]
    with pytest.raises(ValueError, match="changed learning settings"):
        run("resumed", 4, 1, "--resume", "--distinct-times", "1")
