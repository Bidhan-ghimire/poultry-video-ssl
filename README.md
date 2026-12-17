# Poultry video classification with self-supervised learning

Can continued pretraining on unlabeled broiler footage reduce the number of labeled clips needed to recognize chicken behavior at a new site?

## Study design

Compare the original V-JEPA encoder with a copy that receives additional self-supervised training on [Big Broiler](https://github.com/decide-ugent/big-broiler-dataset#unlabelled-data-download-optional). Freeze each encoder, train matched classifiers on the same subsets of ChickenAct, and measure macro-F1 at held-out sites. The study is in the planning stage.

- [Study plan](<Study plan.md>) covers label budgets, controls and evaluation.
- [ChickenAct site groups](<ChickenAct site groups.csv>) assigns 15,250 clips to four proposed evaluation groups. For each fold, hold out one value of `test_site_group`. The two JARTU collections share a location and are grouped together. Use `paper_farm` to reproduce the original five groups.

## Data credit

The CSV is adapted from [ChickenVerse](https://zenodo.org/records/20672799) by Ahmad Amirivojdan, Amin Nasiri, Chetan Badgujar, Shawn Hawkins, Yang Zhao and Hao Gan. The adaptation retains paths, labels, frame counts and farm identifiers from the [source metadata](https://github.com/amirivojdan/ChickenVerse/blob/5a28f8db426c2fb93bdb7c4cb54b02bbb3b4e15f/stats/action_recognition/dataset_stats_per_clip.csv) and replaces the random split field with the proposed site grouping. The CSV is distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

Video files, trained weights, generated embeddings and local experiment runs are excluded from version control.
