# Poultry video classification with self-supervised learning

[![GitHub clones since tracking began](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/poultry-video-ssl/clones.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/tree/engagement/poultry-video-ssl)
[![Unique cloners over 14 days](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/poultry-video-ssl/cloners.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/tree/engagement/poultry-video-ssl)
[![Repository views since tracking began](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/poultry-video-ssl/views.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/tree/engagement/poultry-video-ssl)
[![I used this research](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/poultry-video-ssl/used.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/issues/1#issuecomment-7968586519 "Add a public thumbs-up reaction to this project's comment")

![Proposed research framework comparing the original V-JEPA encoder with one adapted on unlabeled Big Broiler footage. Both are frozen and evaluated on the same six ChickenAct label budgets at held-out sites.](docs/research-framework.drawio.png)

**Proposed research framework** · [Editable draw.io source](docs/research-framework.drawio) · [Full-resolution PNG](docs/research-framework.drawio.png)

Can self-supervised pretraining on unlabeled broiler footage reduce the number of labeled clips needed to classify chicken behavior and improve performance on unseen farms?

## Full study results

At **10% labels**, mean macro-F1 across the four held-out site groups fell from **45.62% to 44.27%** after adaptation. At **50% labels**, pooled macro-F1 improved from 64.98% to 66.43%. The adapted encoder reached the agreed 65.13% target at half the labels. The original encoder missed by just 0.15 points at that budget, so the apparent savings depend on the threshold.

The [full report](docs/study-2026-12-17.md) covers all 144 classifiers, the development split and limitations. Download the [paired results](docs/results/paired-scores.csv) or [per-class recall](docs/results/class-recall.csv).

![ChickenAct macro-F1 across six labeled data budgets and the paired change at 10% labels by site group.](docs/results/label-efficiency.png)

## Study design

We started with two copies of the same V-JEPA ViT-L checkpoint. One kept its original weights. The other continued self-supervised training on unlabeled [Big Broiler](https://github.com/decide-ugent/big-broiler-dataset#unlabelled-data-download-optional) videos. We then froze both encoders and trained separate attentive classifiers on identical subsets of [ChickenAct](https://zenodo.org/records/20672799).

- **Label efficiency.** How many labeled training clips does each model need to reach the same macro-F1 target?
- **Cross-site generalization.** With 10% of training clips labeled, how does macro-F1 change when we hold out each of four site groups in turn?

## Implementation

The [experiment guide](docs/experiments.md) covers setup, archive validation, the paired timing test, continued self-supervised training and the frozen classifier comparison. The commands for the study are separate from the benchmark.

The [first timing benchmark](docs/benchmark-2026-12-17.md) measured 3.81× higher training throughput with four decoding workers on a 223-window pass. Both loaders produced identical final model weights.

The [batch size, coverage and duration pilot](docs/pilot-2026-12-17.md) compared the original encoder with checkpoints from 1 to 16 Big Broiler passes. With 600 labels, mean validation macro-F1 on F02 was 34.04% before adaptation, 36.37% after two passes and 36.11% after four. We selected four passes for broader temporal coverage. JARTU was held out of all development work. F02 informed model selection, making the four-group comparison exploratory.

Use `python -m poultry.prepare` after setup to audit the data and generate nested subsets. The original release and a deduplicated cohort are available for separate comparisons. The published site manifest always describes the original release.

## Study materials

- The [study plan](<Study plan.md>) covers label budgets, controls and evaluation.
- The [ChickenAct site manifest](<ChickenAct site groups.csv>) assigns 15,250 clips to four proposed evaluation groups. For each fold, hold out one value of `test_site_group`. The two JARTU collections share a location and are grouped together. Use `paper_farm` to reproduce the original five groups.

## Data credit

The CSV is adapted from [ChickenVerse](https://zenodo.org/records/20672799) by Ahmad Amirivojdan, Amin Nasiri, Chetan Badgujar, Shawn Hawkins, Yang Zhao and Hao Gan. The adaptation retains paths, labels, frame counts and farm identifiers from the [source metadata](https://github.com/amirivojdan/ChickenVerse/blob/5a28f8db426c2fb93bdb7c4cb54b02bbb3b4e15f/stats/action_recognition/dataset_stats_per_clip.csv) and replaces the random split field with the proposed site grouping. The CSV is distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

Video files, trained weights, generated embeddings and local experiment runs are excluded from version control.
