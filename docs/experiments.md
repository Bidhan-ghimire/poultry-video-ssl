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

## Select settings on development data

The [December pilot](pilot-2026-12-17.md) uses a single development split. It reserves JARTU, draws 600 labeled clips from F03 and F04 for each of seeds 234, 235 and 236, and evaluates on all 2,848 eligible F02 clips. Each encoder is frozen for evaluation. A fresh attentive classifier trains for three epochs per draw. Within a draw the labels, initialization, shuffle order and schedule are fixed across teachers.

For a new approved pilot, prepare the deterministic ChickenAct input cache first. This stores about 10.8 GB of resized RGB frames and checks four fresh decodes. The training tokens are shared among the three heads for the same frozen encoder. When the teacher changes, all tokens are recomputed. Big Broiler SSL never reuses teacher features.

```powershell
& $python -m poultry.devdata
$run = "runs/my-pilot"
& $python -m poultry.pilot $run baseline --minutes 60
& $python -m poultry.pilot $run batch
& $python -m poultry.pilot $run learn --names cover_1 cover_4 repeat_4 cover_8 repeat_8
& $python -m poultry.pilot $run confirm
& $python -m poultry.pilot $run check --names batch_pass2 batch_pass4
& $python -m poultry.pilot_report $run --verify-teachers
```

Start with an unused directory. The baseline establishes one cumulative deadline in `budget.json`. Check remaining time and the exit code after each phase. The CPU report can be rebuilt after the deadline. To continue within the budget, request only unfinished checkpoints with `learn --names`. The December pilot added `cover_2 cover_16 repeat_16` after the batch checks and rebuilt the report. This reconstructs the second pass from the shared first checkpoint and continues both eight-pass branches to 16 passes. Each learning checkpoint includes the student, teacher, predictor and AdamW state and consumes about 5.1 GB. Keep the checkpoint files locally.

The `batch` phase times physical batches of 2, 4 and 8 with eight clips per optimizer step. It buffers identical inputs and masks, warms up each condition on a separate model, and repeats the baseline. The `confirm` phase measures a complete pass with the decoders active at physical sizes 2, 4 and 2. The `check` phase probes the two resulting teachers. These speed tests use a different effective batch from the learning experiment and have their own paired comparison.

Each `learn` pass visits all 223 Big Broiler recordings once, giving 112 updates at batch two. The two branches share the first pass. At 2, 4, 8 or 16 passes, `cover` has sampled a distinct window from each half, quarter, eighth or sixteenth of every video. The `repeat` control returns to the first timestamp in each video, varying spatial crops, flips and masks on exactly the same schedule as `cover`. Comparing these branches at the same pass isolates the effect of sampling new moments. Comparing checkpoints within `repeat` measures additional training with fixed timestamps.

The CPU report checks clip membership, order, labels, stored predictions, recomputed metrics, training windows, matched controls and update counts. With `--verify-teachers`, it also matches the complete evaluated encoder tensors to each saved checkpoint. See `summary.json` for paired differences in percentage points. The three draws vary labels and probe initialization together. They share one SSL trajectory per branch and one validation site. After using F02 for development, treat its result in a later four-group analysis as exploratory and report untouched-site performance separately.

## Adapt and evaluate

The following commands are **separate study runs**. Fix the crop policy, epoch counts, and common label-savings target before inspecting study test results. Use a source audit to establish that the external footage is independent of the downstream test sites. Keep a record of decisions and seeds. The timing deadline does not launch the study.

```powershell
& $python -m poultry.adapt --out runs/adaptation --epochs $sslEpochs --workers $workers --batch 2 --clips-per-recording $clipsPerRecording
& $python -m poultry.study --adapted runs/adaptation/adapted.pt --out runs/paired --cohort unique --head-epochs $probeEpochs --margin-pp $margin
```

Set the five PowerShell variables to the chosen numbers first. Use `--resume` on adaptation to restore the last completed epoch including AdamW state. The original random sampler defaults to `--clips 223` total windows per epoch when `--clips-per-recording` is omitted. The balanced schedule above makes `$sslEpochs * $clipsPerRecording` recording passes. A run of four epochs at one window per recording and one epoch at four windows per recording use the same four recording passes, including a final singleton update in each pass. The grouping controls when checkpoints are written. Add `--distinct-times 1` for the replay control. After 128 passes, reuse requires an explicit power-of-two cap of at most 128.

The separate `--pilot` option on the study command selects the 10% and 100% budgets only. It still evaluates held-out sites, so avoid using those scores to tune settings.

### Reproducing the complete run

The full comparison uses the deduplicated cohort, all six label budgets, three paired seeds and four held-out site groups. The classifier has a fixed schedule of three epochs, batch 16 and AdamW with learning rate 0.001 and weight decay 0.01. The common label-efficiency threshold is the original model's pooled macro-F1 at 100% labels minus two percentage points. The one-point reproducibility check is separate.

Run these commands from the repository root with the Python environment above. Use a new destination. `$pilot` must point to the completed development pilot with its matched four-pass checkpoint. Check the exit status after each step. The first command starts a full adaptation.

```powershell
$run = "runs/full01"
$pilot = "runs/design01"
& $python -m poultry.adapt --out "$run/ssl" --epochs 4 --clips-per-recording 1 --batch 2 --workers 4 --seed 234 --lr 0.000005 --ema 0.998 --verify-steps
& $python -m poultry.verify_training "$run/ssl" $pilot
& $python -m poultry.study_cache $run $pilot
& $python -m poultry.study --adapted "$run/ssl/adapted.pt" --out "$run/paired" --cohort unique --head-epochs 3 --margin-pp 2 --grouped
& $python -m poultry.study_report $run --verify-heads --tables "$run/tables"
```

The training check compares the complete final student, predictor, teacher and optimizer state with the four-pass pilot. For each update it also compares the loss, gradient norm and sampled parameter changes. The cache command checks the two teachers against the original 600-label F02 development draws before the main classifier study. That restricted split excludes JARTU. The study's separate F02 fold uses all three other site groups for its training pool.

The grouped mode keeps each classifier's training independent. For one teacher and training draw, it stages frequently reused tokens on the GPU and in host memory, checking their bytes against the file. Other rows are read on demand. Once all classifiers for a site finish training, they score the same test batches in evaluation mode. Each fit stores the initial classifier hash, epoch order hashes, loss history, timings and checkpoint. To recover an interrupted grouped run, add `--resume` to the same study command. It checks settings and loads matching saved heads. The last command verifies the training and evaluation indices, teacher pairing, initializations, data order, final heads and metrics. It writes a local `report.json`.

The two feature caches occupy about 98 GB combined. Full SSL checkpoints, classifier weights and per-clip predictions are local and ignored by Git.

To regenerate the [comparison figure](results/label-efficiency.png) from the verified report, install the optional plotting dependency and run the following commands.

```powershell
& $python -m pip install matplotlib==3.10.8
& $python -m poultry.study_figure "$run/report.json" "$run/tables/label-efficiency.png"
```

### What is held fixed

- The pilot samples 16 RGB frames every fourth source frame at a random start. It draws a square crop of side 640, 800 or 960 pixels at a random position and applies one horizontal flip decision for the whole sequence. Each crop is resized to 224 × 224. Sampling is uniform over recordings per complete pass. Empty floor and marked birds can occur. Audit crop coverage before settling on this scheme.
- Each update uses Meta's two multi-block masks and L1 loss over normalized teacher targets. Gradients update the student and predictor. The teacher follows by exponential moving average. The pilot uses a constant learning rate of 0.000005, momentum 0.998, AdamW weight decay 0.04 on multidimensional weights and gradient clipping at 10. These are pilot settings for continued training. The batch size is two, with a final singleton on a 223-window epoch.
- For classification, sample 16 uniformly spaced positions from each clip including endpoints. Short clips repeat nearest frames. Both arms use the same 224 × 224 resize and frozen features. A bfloat16 cache of 1,568 × 1,024 values per clip requires approximately 46 GiB per encoder on the unique cohort. Only deterministic features of a frozen encoder are reusable. Training the encoder requires fresh forward passes.
- Use one attentive classifier for each arm, seed, budget and site. Every pair shares the same initialization, data order, head optimizer and schedule. The full comparison has 144 fits over four groups, three seeds and six budgets. Per-run JSON includes predictions, recall, confusion counts and training indices. The primary comparison averages paired site differences at 10% labels. The pooled out-of-fold curves provide a separate comparison of the smallest tested budgets meeting a common target.
- A gain in arm B measures the effect of adding this round of pretraining. A matched amount of continued training on unrelated footage would be needed to isolate how much comes specifically from poultry content.

The [ChickenVerse authors](https://github.com/amirivojdan/ChickenVerse#chickenact) already evaluated V-JEPA 2 on held-out farms. [PriVi](https://github.com/ecker-lab/privi#pretraining) continued original V-JEPA pretraining for primate video. This study asks whether continued pretraining on external broiler footage changes the number of labels required on new poultry sites. It retains the original V-JEPA learning objective.
