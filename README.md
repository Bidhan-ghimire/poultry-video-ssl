# Poultry video classification with self-supervised learning

![Proposed research framework comparing the original V-JEPA encoder with one adapted on unlabeled Big Broiler footage. Both are frozen and evaluated on the same six ChickenAct label budgets at held-out sites.](docs/research-framework.drawio.png)

**Proposed research framework** · [Editable draw.io source](docs/research-framework.drawio) · [Full-resolution PNG](docs/research-framework.drawio.png)

Can self-supervised pretraining on unlabeled broiler footage reduce the number of labeled clips needed to classify chicken behavior and improve performance on unseen farms?

## Study design

We plan to start with two copies of the same V-JEPA ViT-L checkpoint. One keeps its original weights. The other continues self-supervised training on unlabeled [Big Broiler](https://github.com/decide-ugent/big-broiler-dataset#unlabelled-data-download-optional) videos. We will then freeze both encoders and train separate attentive classifiers on identical subsets of [ChickenAct](https://zenodo.org/records/20672799).

- **Label efficiency.** How many labeled training clips does each model need to reach the same macro-F1 target?
- **Cross-site generalization.** With 10% of training clips labeled, how does macro-F1 change when we hold out each of four site groups in turn?

## Implementation

The [experiment guide](docs/experiments.md) covers setup, archive validation, the paired timing test, continued self-supervised training and the frozen classifier comparison. The commands for the study are separate from the benchmark.

The [first timing benchmark](docs/benchmark-2026-12-17.md) measured 3.81× higher training throughput with four decoding workers on a 223-window pass. Both loaders produced identical final model weights.

The [batch size, coverage and duration pilot](docs/pilot-2026-12-17.md) compared the original encoder with checkpoints from 1 to 16 Big Broiler passes. With 10% of the training labels, mean validation macro-F1 on F02 was 34.04% before adaptation, 36.37% after two passes and 36.11% after four. The differences among the first four passes were small. The full label-efficiency study and independent site evaluation are pending.

Use `python -m poultry.prepare` after setup to audit the data and generate nested subsets. The original release and a deduplicated cohort are available for separate comparisons. The published site manifest always describes the original release.

## Study materials

- The [study plan](<Study plan.md>) covers label budgets, controls and evaluation.
- The [ChickenAct site manifest](<ChickenAct site groups.csv>) assigns 15,250 clips to four proposed evaluation groups. For each fold, hold out one value of `test_site_group`. The two JARTU collections share a location and are grouped together. Use `paper_farm` to reproduce the original five groups.

## Data credit

The CSV is adapted from [ChickenVerse](https://zenodo.org/records/20672799) by Ahmad Amirivojdan, Amin Nasiri, Chetan Badgujar, Shawn Hawkins, Yang Zhao and Hao Gan. The adaptation retains paths, labels, frame counts and farm identifiers from the [source metadata](https://github.com/amirivojdan/ChickenVerse/blob/5a28f8db426c2fb93bdb7c4cb54b02bbb3b4e15f/stats/action_recognition/dataset_stats_per_clip.csv) and replaces the random split field with the proposed site grouping. The CSV is distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

Video files, trained weights, generated embeddings and local experiment runs are excluded from version control.
