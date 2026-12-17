"""Pin upstream V-JEPA in the ignored project cache and check the model download."""
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVISION = "51c59d518fc63c08464af6de585f78ac0c7ed4d5"
URL = "https://dl.fbaipublicfiles.com/jepa/vitl16/vitl16.pth.tar"


def main():
    checkout = Path(os.environ.get("JEPA_ROOT", ROOT / ".cache/jepa")).resolve()
    if not checkout.exists():
        checkout.mkdir(parents=True)
        subprocess.run(["git", "init", "-q", str(checkout)], check=True)
        subprocess.run(["git", "-C", str(checkout), "fetch", "--depth=1",
                        "https://github.com/facebookresearch/jepa.git", REVISION], check=True)
        subprocess.run(["git", "-C", str(checkout), "checkout", "--detach", REVISION], check=True)
    rev = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if rev != REVISION:
        raise RuntimeError(f"Different upstream checkout at {checkout}. Set JEPA_ROOT to an unused path.")
    from .jepa import WEIGHTS, check_weights
    WEIGHTS.parent.mkdir(exist_ok=True)
    if not WEIGHTS.exists():
        part = WEIGHTS.with_name(WEIGHTS.name + ".part")
        subprocess.run(["curl", "--fail", "--location", "--continue-at", "-", "--retry", "4",
                        "--output", str(part), URL], check=True)
        check_weights(part)
        part.replace(WEIGHTS)
    else:
        check_weights()
    print("Verified original V-JEPA ViT-L/16 and reference revision", rev)


if __name__ == "__main__":
    main()
