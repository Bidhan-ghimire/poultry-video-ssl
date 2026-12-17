"""Original V-JEPA ViT-L/16, single-device domain adaptation and frozen evaluation."""

import hashlib
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .media import ROOT

JEPA = Path(os.environ.get("JEPA_ROOT", ROOT / ".cache" / "jepa")).resolve()
if not (JEPA / "src/models/vision_transformer.py").is_file():
    raise RuntimeError("Missing original V-JEPA code. Follow the setup in docs/experiments.md.")
sys.path.insert(0, str(JEPA))

from src.masks.multiblock3d import MaskCollator
from src.models.attentive_pooler import AttentiveClassifier
from src.models.predictor import vit_predictor
from src.models.vision_transformer import vit_large

WEIGHTS = ROOT / "weights" / "vitl16.pth.tar"
SHA256 = "0cd3bfce97d04891a31eac70d573ef94f423d858a6b0dc0b3ddf5f8d00b33fe4"
CONFIG = yaml.safe_load((JEPA / "configs/pretrain/vitl16.yaml").read_text(encoding="utf8"))
INPUT = dict(img_size=224, patch_size=16, num_frames=16, tubelet_size=2, uniform_power=True)


def check_weights(path=WEIGHTS):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected ViT-L checkpoint. Verify the download.")


def deterministic(seed):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def load_weights(path=WEIGHTS):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def load_module(construct, state, device):
    # Construct shapes without allocating an extra initialized copy of ViT-L.
    with torch.device("meta"):
        model = construct()
    weights = {k.removeprefix("module.").removeprefix("backbone."): v for k, v in state.items()}
    if torch.device(device).type == "cpu":
        weights = {k: v.clone() for k, v in weights.items()}
    model.load_state_dict(weights, strict=True, assign=True)
    return model.to(device)


def encoder(state, device="cuda"):
    return load_module(lambda: vit_large(**INPUT), state, device)


def predictor(state, device="cuda"):
    cfg = CONFIG["model"]
    return load_module(lambda: vit_predictor(
        **INPUT, embed_dim=1024, num_heads=16, depth=cfg["pred_depth"],
        predictor_embed_dim=cfg["pred_embed_dim"], use_mask_tokens=True,
        num_mask_tokens=len(CONFIG["mask"])), state, device)


def frozen(path=WEIGHTS, device="cuda"):
    model = encoder(load_weights(path)["target_encoder"], device)
    return model.eval().requires_grad_(False)


def probe(classes, device="cuda"):
    return AttentiveClassifier(embed_dim=1024, num_heads=16, depth=1,
                               num_classes=classes).to(device)


def masks_for(batch, count, seed):
    """Use Meta's two mask generators. Plan on CPU before decoder workers run."""
    collator = MaskCollator(cfgs_mask=CONFIG["mask"], crop_size=224,
                            num_frames=16, patch_size=16, tubelet_size=2)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return [collator([0] * batch)[1:] for _ in range(count)]


def normalize(samples, device="cuda"):
    x = torch.from_numpy(np.stack(samples)).to(device).permute(0, 4, 1, 2, 3).float()
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
    return x.div_(255).sub_(mean).div_(std).contiguous()


def ssl_loss(student, teacher, pred, clips, masks):
    """The teacher is unmasked. Its features are used solely as loss targets."""
    visible, hidden = [[m.to(clips.device) for m in group] for group in masks]
    with torch.no_grad():
        full = teacher(clips)
        full = F.layer_norm(full, (full.size(-1),))
    losses = []
    for i, (context, target) in enumerate(zip(visible, hidden, strict=True)):
        features = student(clips, masks=context)
        estimate = pred(features, None, context, target, mask_index=i)
        reference = torch.gather(full, 1, target.unsqueeze(-1).expand(-1, -1, full.size(-1)))
        losses.append(F.l1_loss(estimate.float(), reference.float()))
    return torch.stack(losses).mean()


class Adaptation:
    """One AdamW and one EMA update per effective batch, including in timing tests."""

    def __init__(self, lr=5e-6, momentum=0.998, device="cuda"):
        init = load_weights()
        self.student = encoder(init["encoder"], device).train()
        self.teacher = encoder(init["target_encoder"], device).eval().requires_grad_(False)
        self.predictor = predictor(init["predictor"], device).train()
        self.momentum = momentum
        self.device = device
        self.params = [p for net in (self.student, self.predictor)
                       for p in net.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW([
            {"params": [p for p in self.params if p.ndim > 1], "weight_decay": 0.04},
            {"params": [p for p in self.params if p.ndim == 1], "weight_decay": 0.0},
        ], lr=lr, fused=device == "cuda")
        self.online = [p.detach() for p in self.student.parameters() if p.requires_grad]
        self.targets = [t for s, t in zip(self.student.parameters(), self.teacher.parameters(), strict=True)
                        if s.requires_grad]

    def step(self, samples, masks):
        clips = normalize(samples, self.device)
        return self.step_tensor(clips, masks, len(samples))

    def step_tensor(self, clips, masks, microbatch):
        """Split the already masked batch, accumulating a sample-weighted mean loss."""
        total = len(clips)
        if microbatch <= 0 or not total:
            raise ValueError("Invalid microbatch or empty input")
        self.opt.zero_grad(set_to_none=True)
        pieces = []
        for start in range(0, total, microbatch):
            view = clips[start:start+microbatch]
            pair = [[m[start:start+len(view)] for m in group] for group in masks]
            with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
                loss = ssl_loss(self.student, self.teacher, self.predictor, view, pair)
            if len(view) != total:
                loss = loss * (len(view) / total)
            loss.backward()
            pieces.append(loss.detach())
        grad = torch.nn.utils.clip_grad_norm_(self.params, 10.0, error_if_nonfinite=True)
        self.opt.step()
        with torch.no_grad():
            torch._foreach_mul_(self.targets, self.momentum)
            torch._foreach_add_(self.targets, self.online, alpha=1 - self.momentum)
        return torch.stack(pieces).sum(), grad.detach()

    def state(self):
        return {"encoder": self.student.state_dict(), "predictor": self.predictor.state_dict(),
                "target_encoder": self.teacher.state_dict()}
