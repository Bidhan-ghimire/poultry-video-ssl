"""Compare the full SSL run to the matched four-pass pilot on CPU."""
import argparse
import json
from pathlib import Path

import torch

from .engine import tensor_digest, write_json
from .jepa import load_weights


def same(a, b):
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def compare_steps(history, reference):
    epochs = list(zip(history, reference, strict=True))
    updates = [(x, y) for a, b in epochs for x, y in zip(a["steps"], b["steps"], strict=True)]
    return dict(
        clips=sum(s["clip_count"] for s, _ in updates), updates=len(updates),
        equal_inputs_and_masks=all(a["inputs_sha256"] == b["inputs_sha256"] for a, b in epochs),
        equal_schedule=all(x["clip_count"] == y["clip_count"] for x, y in updates),
        equal_sample_updates=all(x["update_sha256"] == y["update_sha256"] for x, y in updates),
        max_loss_delta=max(abs(x["loss"]-y["loss"]) for x, y in updates),
        max_grad_norm_delta=max(abs(x["grad_norm"]-y["grad_norm"]) for x, y in updates),
        max_update_norm_delta=max(abs(x["update_norm"]-y["update_norm"]) for x, y in updates))


def verify(directory, pilot):
    torch.set_num_threads(4)
    final = load_weights(directory/"latest.pt")
    adapted = load_weights(directory/"adapted.pt")
    ref = load_weights(pilot/"cover_4.pt")
    expected = json.loads((pilot/"cover_4.json").read_text(encoding="utf8"))
    config = final["config"]
    if (config["base_sha256"] != ref["base"] or config["batch"] != ref["batch"]
            or config["seed"] != ref["seed"] or config != adapted["config"]):
        raise ValueError("Pilot and study settings differ")
    history = final["history"]
    check = compare_steps(history, ref["history"])
    states = {k: same(final[k], ref[k]) for k in ("encoder", "target_encoder", "predictor", "optimizer")}
    teacher = tensor_digest(adapted["target_encoder"].values())
    states["exported_teacher"] = teacher == expected["teacher_sha256"]
    matched = (all(states.values()) and check["equal_inputs_and_masks"] and check["equal_schedule"]
               and check["equal_sample_updates"] and check["max_loss_delta"] == 0
               and check["max_grad_norm_delta"] == 0 and check["max_update_norm_delta"] == 0)
    profile = {k: sum(p[k] for p in history) for k in
               ("epoch_s", "gpu_s", "exposed_wait_s", "decode_worker_s")}
    profile.update(gaps_s=[p["between_epochs_s"] for p in history if p["between_epochs_s"] is not None],
                   peak_mib=max(p["peak_allocated_mib"] for p in history),
                   loss_by_pass=[sum(s["loss"]*s["clip_count"] for s in p["steps"])/p["clips"]
                                 for p in history])
    return dict(matched=matched, teacher_sha256=teacher, states_equal=states,
                steps=check, profile=profile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("pilot", type=Path)
    args = parser.parse_args()
    result = verify(args.directory, args.pilot)
    write_json(args.directory/"verification.json", result)
    print(json.dumps(result, indent=2))
    if not result["matched"]:
        raise ValueError("Full training deviated from pilot repeat noise")


if __name__ == "__main__":
    main()
