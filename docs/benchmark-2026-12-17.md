# V-JEPA training benchmark · 17 December 2026

**Use ordered prefetch with four CPU decoding workers for the next run.** In one paired pass across 223 Big Broiler recordings, it reduced elapsed training time from 196.51 to 51.51 seconds. This saved 144.99 seconds, or 73.8%. The throughput ratio was 3.81×. The model, GPU precision, clips, masks, batch order and optimizer schedule stayed fixed.

This benchmark tested input delivery within experiment B. The effect of poultry pretraining on classification is still unknown. No full study run has started.

## Training measurements

| Input delivery | Clips | Updates | Elapsed (s) | Data wait (s) | GPU interval (s) | Epoch gap (s) | Peak allocated (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Serial | 20 | 10 | 18.25 | 14.91 | 3.29 | 1.58 | 8,543 |
| Serial repeat | 20 | 10 | 23.22 | 19.22 | 3.91 | 1.91 | 8,543 |
| Prefetch, 1 worker | 20 | 10 | 15.54 | 11.86 | 3.63 | 1.55 | 8,543 |
| Prefetch, 4 workers | 20 | 10 | 7.01 | 2.31 | 4.63 | 1.31 | 8,543 |
| Serial, one recording pass | 223 | 112 | 196.51 | 160.66 | 35.39 | — | 8,628 |
| Prefetch, 4 workers, one recording pass | 223 | 112 | 51.51 | 0.86 | 49.80 | — | 8,628 |

The two short serial measurements differed by 4.97 seconds. The single-worker saving of 2.71 seconds was smaller than that variation. Four workers saved 11.25 seconds against the faster short baseline and also reduced time on the longer pass. Throughput increased from 1.13 to 4.33 clips/s. The GPU interval grew while exposed waiting fell. Peak reserved memory on both long passes was 8,900 MiB.

The short measurements use two 10-clip epochs with one between-epoch interval. A recording pass samples one 16-frame window per source, approximately 2.4 seconds between its first and last frames. It does not exhaust the 37 hours of footage. Wall time includes data delivery, per-step synchronization, and verification. It excludes warm-up, model loading, end-of-run hashing and checkpoint writes. No projection to a full training schedule is included.

## Equivalence checks

- Each condition reloaded the released V-JEPA ViT-L/16 checkpoint after discarded warm-up. Batch size was two, with one final singleton on the longer pass. The pilot used the two upstream masks, bfloat16 autocast, AdamW at 0.000005 and EMA momentum 0.998.
- Input and mask hashes agreed across conditions of the same length. All individual loss and gradient-norm differences were zero. A sampled change from every trainable tensor agreed on each step. Complete final student, teacher, predictor and both AdamW moment hashes also matched, including on the 112-update runs.
- For the downstream check we took the teacher from each **10-update** run. Both had identical weights, so the two probes could reuse the same deterministic feature cache. We trained separate, identically seeded attentive classifiers for three epochs on 600 clips, 10% of the cleaned F03 and F04 pool. All 2,848 F02 clips were held out for validation. JARTU was excluded from this check.
- Both probes returned 37.09% macro-F1 with identical predictions and classifier weights. The difference was 0.00 percentage points against a one-point tolerance. F02 has no feeding ground truth. Its 27 feeding false positives were counted and feeding recall is undefined. This is a development split with one seed. These scores are unsuitable for estimating the eventual A/B effect.

## Data and limits

The ChickenAct scan identified 14 byte-identical pairs, all within groups. Thirteen pairs agreed on the label. One identical video appears under both litter pecking and litter scratching. The validation cohort retains one clip from each agreeing pair and excludes both ambiguous copies, leaving 15,235 clips. The source archives and original CSV are unchanged. Byte checks do not rule out overlapping footage or establish independent physical farms.

Local crops can include background alone. Bird coverage, source provenance, adaptation duration, classifier schedule and the label-savings margin remain open study decisions. The one-point speed-test tolerance is separate from that margin.

Hardware was one NVIDIA GeForce RTX 5080 with 16 GB of VRAM, running PyTorch 2.10.0+cu128 and Python 3.12.16 on Windows. An earlier attempt stopped on a CUDA memory error coinciding with heavy host memory pressure. The comparison above restarted from the released checkpoint using the same batch and learning procedure. Background workload varied. The benchmark, retry and downstream check took 13 min 52 s of the 30 min allowance.

See the [experiment guide](experiments.md) for reproducible commands. The local raw records are `runs/pilot02/benchmark.json`, `runs/pilot02/validation.json` and `runs/audit/audit.json`. The earlier incomplete timing run is under `runs/pilot01`. These files, data and model weights stay outside version control.
