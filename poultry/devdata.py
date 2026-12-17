"""Identical 10% development draws for paired pilots. Never load JARTU video."""
import argparse
import hashlib
import json
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .media import DATA, ROOT, audit, chicken_clip, manifest, split

# Bump for any change in the deterministic ChickenAct sampling/resize transform.
VERSION = "chickenact-round16-direct224-rgb-v1"
CACHE = ROOT / ".cache" / "chickenact-dev"
SEEDS = (234, 235, 236)
SHAPE = (16, 224, 224, 3)


def draws(rows, seeds=SEEDS):
    keep, _ = audit(rows)
    trains = {}
    dev = None
    for seed in seeds:
        train, test = split(rows, keep, "F02", seed, 10, omit=("JARTU",))
        if dev is not None and test != dev:
            raise ValueError("Development set changed")
        trains[seed] = train
        dev = test
    if not dev or any(len(v) != 600 for v in trains.values()) or len(dev) != 2848:
        raise ValueError("Unexpected development split")
    union = list(dict.fromkeys(i for train in trains.values() for i in train))
    if set(dev) & set(union):
        raise ValueError("Development site overlaps training")
    return trains, union, dev


def layout(rows, ids, z):
    return dict(version=VERSION, clips=[(rows[i]["clip"], z.getinfo(rows[i]["clip"]).CRC,
                                        z.getinfo(rows[i]["clip"]).file_size) for i in ids])


def cache_path(description):
    fingerprint = hashlib.sha256(json.dumps(description, sort_keys=True).encode()).hexdigest()
    return CACHE / (fingerprint + ".npy")


def inputs(rows, ids, create=False, workers=4):
    """Raw uint8 cache is shared across encoders. Features must be recomputed."""
    with zipfile.ZipFile(DATA / "ChickenAct" / "ChickenAct.zip") as z:
        desc = layout(rows, ids, z)
        target = cache_path(desc)
        shape = (len(ids), *SHAPE)
        if not target.exists():
            if not create:
                raise FileNotFoundError("Run python -m poultry.devdata first")
            CACHE.mkdir(parents=True, exist_ok=True)
            part = target.with_suffix(f".{os.getpid()}.tmp")
            buf = np.lib.format.open_memmap(part, mode="w+", shape=shape, dtype=np.uint8)
            start = time.monotonic()

            def read(i):
                return chicken_clip(z.read(rows[i]["clip"]))

            with ThreadPoolExecutor(workers) as pool:
                # Bound outstanding futures to avoid holding decoded clips twice.
                for offset in range(0, len(ids), 32):
                    for j, clip in enumerate(pool.map(read, ids[offset:offset+32])):
                        buf[offset+j] = clip
                    if offset % 512 == 0:
                        print(f"  {offset}/{len(ids)}  {time.monotonic()-start:.1f}s", flush=True)
            buf.flush()
            del buf
            part.replace(target)
            target.with_suffix(".json").write_text(json.dumps(desc, indent=1), encoding="utf8")
        arr = np.load(target, mmap_mode="r", allow_pickle=False)
        if arr.dtype != np.uint8 or arr.shape != shape:
            raise ValueError("Wrong input cache layout")
        return arr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    rows = manifest()
    trains, union, dev = draws(rows)
    print("Labeled clips per seed", {s: len(ids) for s, ids in trains.items()},
          "training union", len(union), "validation", len(dev), flush=True)
    raw = inputs(rows, union+dev, create=True, workers=args.workers)
    with zipfile.ZipFile(DATA / "ChickenAct/ChickenAct.zip") as z:
        for pos in (0, len(union)-1, len(union), len(raw)-1):
            i = (union+dev)[pos]
            if not np.array_equal(raw[pos], chicken_clip(z.read(rows[i]["clip"]))):
                raise ValueError(f"Raw cache mismatch at {pos}")
    print("Verified four fresh decodes. Cached bytes", raw.nbytes, flush=True)


if __name__ == "__main__":
    main()
