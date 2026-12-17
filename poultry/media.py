"""Read the original archives directly. No 84 GB uncompressed copy required."""

import csv
import hashlib
import io
import random
import struct
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import av
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SITES = ("JARTU", "F02", "F03", "F04")
BUDGETS = (1, 5, 10, 25, 50, 100)


class Slice(io.RawIOBase):
    """Seekable, bounded window on an uncompressed MP4 inside a ZIP."""

    def __init__(self, path, offset, length):
        super().__init__()
        self.file = open(path, "rb")
        self.offset, self.length, self.pos = offset, length, 0
        self.file.seek(offset)

    def close(self):
        self.file.close()
        super().close()

    def tell(self):
        return self.pos

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        pos = (0, self.pos, self.length)[whence] + offset
        if pos < 0:
            raise ValueError("Negative offset")
        self.pos = pos
        self.file.seek(self.offset + pos)
        return pos

    def read(self, size=-1):
        n = max(0, self.length - self.pos)
        buf = self.file.read(n if size < 0 else min(n, size))
        self.pos += len(buf)
        return buf


@dataclass(frozen=True)
class Recording:
    archive: Path
    name: str
    offset: int
    size: int

    def open(self):
        return Slice(self.archive, self.offset, self.size)


def recordings(folder=DATA / "BigBroiler"):
    sources = []
    for path in sorted(folder.glob("big-broiler-unlabelled_v1_p*.zip")):
        with zipfile.ZipFile(path) as archive, path.open("rb") as f:
            for info in archive.infolist():
                if not info.filename.endswith(".mp4"):
                    continue
                if info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 1:
                    raise ValueError(f"Expected a stored, unencrypted MP4: {info.filename}")
                f.seek(info.header_offset)
                header = f.read(30)
                if header[:4] != b"PK\x03\x04":
                    raise ValueError("Damaged local ZIP header")
                offset = info.header_offset + 30 + sum(struct.unpack_from("<HH", header, 26))
                sources.append(Recording(path, info.filename, offset, info.file_size))
    if len(sources) != 223 or len({s.name for s in sources}) != 223:
        raise ValueError(f"Expected 223 distinct videos, got {len(sources)}")
    return sorted(sources, key=lambda s: s.name)


@dataclass(frozen=True)
class Window:
    source: Recording
    seconds: float
    x: int
    y: int
    size: int
    flip: bool


def schedule(sources, count, seed):
    """Shuffle without replacement per pass, independent of worker scheduling."""
    rng = random.Random(seed)
    windows = []
    while len(windows) < count:
        for source in rng.sample(sources, len(sources)):
            edge = rng.choice((640, 800, 960))
            x = rng.randrange(0, 2688 - edge + 1, 2)
            y = rng.randrange(0, 1520 - edge + 1, 2)
            windows.append(Window(source, rng.uniform(0, 596), x, y, edge, rng.random() < 0.5))
            if len(windows) == count:
                break
    return windows


def balanced_pass(sources, seed, epoch, distinct=128):
    """One window per source, visiting both halves, all quarters, etc. before reuse.

    The first 2**k passes hit every equal-duration stratum once per recording.
    A smaller distinct value replays the same times with the same sequence of
    spatial augmentations and source order as the broader-coverage condition.
    """
    if not (1 <= distinct <= 128 and distinct & (distinct - 1) == 0) or epoch < 0:
        raise ValueError("Use a nonnegative pass and a power of two from 1 to 128")
    jobs = schedule(sources, len(sources), seed + epoch)
    width = 600 / 128
    # Reversing the bits visits the most distant half-interval first.
    offset = int(f"{epoch % distinct:07b}"[::-1], 2)
    result = []
    for window in jobs:
        name = window.source.name
        rng = random.Random(f"{seed}/{name}/offset")
        slot = offset ^ rng.randrange(128)
        jitter = random.Random(f"{seed}/{name}/{slot}/time")
        # Leave four seconds before the end of each bin for the 2.4 s view.
        t = slot * width + jitter.uniform(0.0, width - 4.0)
        result.append(replace(window, seconds=t))
    return result


def decode(window):
    """Return 16 RGB samples, four source frames apart, with a single spatial transform."""
    frames = []
    with window.source.open() as f, av.open(f, format="mp4") as video:
        stream = video.streams.video[0]
        stream.thread_count = 3
        if (stream.width, stream.height) != (2688, 1520):
            raise ValueError(f"Unexpected resolution in {window.source.name}")
        target = (stream.start_time or 0) + int(window.seconds / float(stream.time_base))
        video.seek(target, stream=stream)
        index = 0
        for frame in video.decode(stream):
            if frame.pts is None or frame.pts < target:
                continue
            if index % 4 == 0:
                x, y, n = window.x, window.y, window.size
                rgb = frame.to_ndarray(format="rgb24")[y:y+n, x:x+n]
                if rgb.shape[:2] != (n, n):
                    raise ValueError("Crop exceeds video bounds")
                im = Image.fromarray(rgb).resize((224, 224), Image.Resampling.BICUBIC)
                frames.append(np.asarray(im))
                if len(frames) == 16:
                    break
            index += 1
    if len(frames) != 16:
        raise ValueError(f"Short decode: {window}")
    clip = np.stack(frames)
    return clip[:, :, ::-1, :].copy() if window.flip else clip


def manifest():
    with (ROOT / "ChickenAct site groups.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def audit(rows, path=DATA / "ChickenAct" / "ChickenAct.zip"):
    """Flag byte duplicates. Exclude conflicting groups, keep one per consistent group."""
    by_path = {r["clip"]: r for r in rows}
    if len(by_path) != len(rows) or len(rows) != 15250:
        raise ValueError("Missing or repeated ChickenAct path")
    if set(r["test_site_group"] for r in rows) != set(SITES):
        raise ValueError("Unexpected ChickenAct group")
    buckets, exact = defaultdict(list), defaultdict(list)
    with zipfile.ZipFile(path) as z:
        files = [i for i in z.infolist() if i.filename.endswith(".mp4")]
        if len(files) != len(rows) or {i.filename for i in files} != set(by_path):
            raise ValueError("ZIP paths and manifest disagree")
        for info in files:
            buckets[(info.file_size, info.CRC)].append(info.filename)
        for names in buckets.values():
            if len(names) > 1:
                for name in names:
                    exact[hashlib.sha256(z.read(name)).hexdigest()].append(name)
    excluded, groups = set(), []
    for sha, names in sorted(exact.items()):
        if len(names) < 2:
            continue
        names.sort()
        if len({by_path[n]["test_site_group"] for n in names}) != 1:
            raise ValueError(f"Cross-site duplicate: {names}")
        conflict = len({by_path[n]["class"] for n in names}) > 1
        skip = names if conflict else names[1:]
        excluded.update(skip)
        groups.append(dict(sha256=sha, clips=names, conflict=conflict, excluded=skip))
    keep = [i for i, r in enumerate(rows) if r["clip"] not in excluded]
    report = dict(release=len(rows), eligible=len(keep), duplicates=groups,
                  sites=dict(Counter(rows[i]["test_site_group"] for i in keep)))
    return keep, report


def split(rows, eligible, held_out, seed, budget, omit=()):
    if held_out not in SITES or held_out in omit or not 0 < budget <= 100:
        raise ValueError("Invalid held-out group or label budget")
    test = [i for i in eligible if rows[i]["test_site_group"] == held_out]
    train = [i for i in eligible if rows[i]["test_site_group"] not in (held_out, *omit)]
    random.Random(seed).shuffle(train)
    return train[:round(len(train) * budget / 100)], test


def chicken_clip(raw):
    """One deterministic 16-frame view. Short clips repeat samples by nearest index."""
    with av.open(io.BytesIO(raw), format="mp4") as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        n = stream.frames
        if n <= 0:
            raise ValueError("ChickenAct clip has no frame count")
        wanted = np.rint(np.linspace(0, n - 1, 16)).astype(int)
        unique = set(wanted)
        views = {}
        for i, frame in enumerate(video.decode(stream)):
            if i in unique:
                views[i] = frame.reformat(width=224, height=224, format="rgb24").to_ndarray()
        if set(views) != unique:
            raise ValueError("Incomplete ChickenAct decode")
        return np.stack([views[i] for i in wanted])
