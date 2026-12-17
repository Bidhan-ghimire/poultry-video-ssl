# Running the poultry video study

This repository uses the original [V-JEPA ViT-L/16](https://github.com/facebookresearch/jepa/tree/51c59d518fc63c08464af6de585f78ac0c7ed4d5). Arm A keeps the released teacher encoder. Arm B starts from the same release and continues masked feature prediction on unlabeled Big Broiler video. Both arms use the same frozen evaluation protocol. No study accuracy is implied by the timing tests.

## Local setup

Use Python 3.12, Git, curl and an NVIDIA GPU supporting bfloat16 for this configuration. Run the commands at the repository root. All examples use PowerShell. Select the correct [PyTorch wheel](https://pytorch.org/get-started/previous-versions/) for other hardware.

```powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
& $python -m poultry.setup_model
```

The setup script checks out the reference code in `.cache/jepa` and downloads [Meta's original checkpoint](https://dl.fbaipublicfiles.com/jepa/vitl16/vitl16.pth.tar) to `weights/vitl16.pth.tar`. It checks the SHA-256 observed on the first verified load of this release. The reference code and weights retain their [upstream license](https://github.com/facebookresearch/jepa/blob/51c59d518fc63c08464af6de585f78ac0c7ed4d5/LICENSE). For an existing clone at the pinned revision, set `JEPA_ROOT` before running setup.

## Prepare the data

Keep these files in their original archives. Dataset downloads, weights, caches and run outputs are ignored by Git.

- [Big Broiler unlabeled release](https://github.com/decide-ugent/big-broiler-dataset#unlabelled-data-download-optional) in `data/BigBroiler/big-broiler-unlabelled_v1_p1.zip` through `p4.zip`. The reader seeks directly inside each stored MP4.
- [ChickenAct](https://zenodo.org/records/20672799) in `data/ChickenAct/ChickenAct.zip`. Keep class folders intact. Filenames alone are ambiguous.

```powershell
& $python -m poultry.prepare
& $python -m pytest -q
```

The audit in `runs/audit` checks the 223 video headers, reconciles all 15,250 paths, and verifies potential exact duplicates with SHA-256. The file `splits.json` stores zero-based row indices relative to the checked-in CSV, a shuffled order for each training set, and the size of each nested prefix. No test label is used to order training data. The separate missing-class counts are descriptive.

Two cohort options are supported. The original release preserves every row. The unique cohort retains the first path in sorted order per identical same-label group and drops both clips from the one group with conflicting labels. It contains 15,235 clips. For the timing validation we use the unique cohort. This check addresses byte copies only. Overlapping source intervals, re-encodes and physical farm independence still need provenance checks.

## Time the training loop

Use an unused run directory. The timing experiment below starts from the same pretrained weights for each condition, discards warm-up, and replays identical tensors, masks and AdamW steps. Compare serial decoding twice, ordered prefetch with one worker, then four workers. The optional recording pass runs if a candidate beats repeat noise and the time remaining permits it.

```powershell
& $python -m poultry.benchmark --out runs/timing --minutes 21 --confirm
& $python -m poultry.validate runs/timing --minutes 30
```

The second budget is cumulative from the start of the first measurement, including any delay between commands. To preserve a deadline on a retry, pass the original `started_unix` to `--started-unix`. Profiling includes CUDA synchronization at each update, input hashing, and sampled parameter changes. Timing excludes model loading, final state hashing and checkpoint writes. Decode worker time overlaps between threads and cannot be added to GPU time. The epoch gap is the interval from the last update to the first ready batch of the next epoch.

The benchmark checks every loss, gradient norm and a sample of the parameter delta from every trainable tensor on every step. It also compares complete final student, teacher, predictor and optimizer moment hashes. The validation command uses the two short-run teacher checkpoints. When their tensors and clip lists match, their frozen token cache can be shared. It trains two separately initialized copies of the same attentive head from a matching seed on 600 clips (10% of F03 and F04) and checks all 2,848 F02 validation clips. JARTU is untouched. F02 has no feeding examples, so its macro-F1 covers classes present in ground truth. False positives for absent classes are still counted. This test compares loading strategies within arm B and cannot establish a benefit of SSL.

## Adapt and evaluate

The following commands are **separate study runs**. Fix the crop policy, epoch counts, and common label-savings target before inspecting study test results. Use a source audit to establish that the external footage is independent of the downstream test sites. Keep a record of decisions and seeds. The timing deadline does not launch the study.

```powershell
& $python -m poultry.adapt --out runs/adaptation --epochs $sslEpochs --workers $workers
& $python -m poultry.study --adapted runs/adaptation/adapted.pt --out runs/paired --cohort unique --head-epochs $probeEpochs --margin-pp $margin
```

Set the four PowerShell variables to the chosen numbers first. Use `--resume` on adaptation to restore the last completed epoch including AdamW state. `--clips` controls windows per epoch. `--pilot` on the study command selects the 10% and 100% budgets only. It still evaluates held-out sites, so avoid using those scores to tune settings.

### What is held fixed

- The pilot samples 16 RGB frames every fourth source frame at a random start. It draws a square crop of side 640, 800 or 960 pixels at a random position and applies one horizontal flip decision for the whole sequence. Each crop is resized to 224 × 224. Sampling is uniform over recordings per complete pass. Empty floor and marked birds can occur. Audit crop coverage before settling on this scheme.
- Each update uses Meta's two multi-block masks and L1 loss over normalized teacher targets. Gradients update the student and predictor. The teacher follows by exponential moving average. The pilot uses a constant learning rate of 0.000005, momentum 0.998, AdamW weight decay 0.04 on multidimensional weights and gradient clipping at 10. These are pilot settings for continued training. The batch size is two, with a final singleton on a 223-window epoch.
- For classification, sample 16 uniformly spaced positions from each clip including endpoints. Short clips repeat nearest frames. Both arms use the same 224 × 224 resize and frozen features. A bfloat16 cache of 1,568 × 1,024 values per clip requires approximately 46 GiB per encoder on the unique cohort. Only deterministic features of a frozen encoder are reusable. Training the encoder requires fresh forward passes.
- Use one attentive classifier for each arm, seed, budget and site. Every pair shares the same initialization, data order, head optimizer and schedule. The full comparison has 144 fits over four groups, three seeds and six budgets. Per-run JSON includes predictions, recall, confusion counts and training indices. The primary comparison averages paired site differences at 10% labels. The pooled out-of-fold curves provide a separate comparison of the smallest tested budgets meeting a common target.
- A gain in arm B measures the effect of adding this round of pretraining. A matched amount of continued training on unrelated footage would be needed to isolate how much comes specifically from poultry content.

The [ChickenVerse authors](https://github.com/amirivojdan/ChickenVerse#chickenact) already evaluated V-JEPA 2 on held-out farms. [PriVi](https://github.com/ecker-lab/privi#pretraining) continued original V-JEPA pretraining for primate video. This study asks whether continued pretraining on external broiler footage changes the number of labels required on new poultry sites. It retains the original V-JEPA learning objective.
