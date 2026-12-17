# Can unlabeled poultry videos reduce the need for behavior labels on new farms?

**Study plan · 17 December 2026 · Video classification**

**Development split used on 17 December.** The [parameter pilot](docs/pilot-2026-12-17.md) used F03 and F04 to fit classifiers and F02 for checkpoint comparisons. JARTU remained outside development. Freeze the settings before evaluating JARTU and report that result separately. Because F02 informed model selection, the four-group comparison below is exploratory. A confirmatory claim across several unseen farms needs independent test sites or a protocol that repeats selection entirely inside each training fold.

The primary experiment is continued self-supervised pretraining (SSL) on poultry footage. Vary the number of labeled clips to measure its effect. Keep class-balanced few-shot experiments and architecture comparisons for follow-up work.

## One checkpoint, two paths

Start from the same general-purpose V-JEPA ViT-L checkpoint in both arms. [PriVi, CVPR 2026](https://privi.eckerlab.org/) is a methodological precedent. Its [training repository](https://github.com/ecker-lab/privi#pretraining) identifies the original V-JEPA weights and implements continued pretraining. The primate-specific checkpoint would introduce an extra domain.

| Arm | Before classification | During classification |
|---|---|---|
| Baseline | Retain the original encoder | Freeze it and train a small attentive classifier |
| Poultry SSL | Update the encoder by predicting masked video features on external broiler footage, without behavior labels | Freeze the adapted encoder and train the same type of classifier from the same initialization |

Use only the [Big Broiler unlabeled release](https://github.com/decide-ugent/big-broiler-dataset#unlabelled-data-download-optional) for the initial adaptation. The authors list 223 ten-minute videos, about 37 hours 10 minutes, across four archives totaling 83.54 GB. Before training, confirm source sites, non-overlap with ChickenAct, and how much of each frame an individual bird occupies. Compare sample views with ChickenAct's single-bird clips. If the views are very wide, pilot local spatiotemporal crops. Record the crop policy before looking at test results.

With an independent external dataset, pretrain once and reuse that checkpoint across all folds. If any ChickenAct footage is included in SSL, train a separate adapted checkpoint per fold with the entire test group excluded. Never use test videos for adaptation, normalization estimates, tuning or checkpoint selection.

## Test on held-out locations

[ChickenAct](https://zenodo.org/records/20672799) supplies the 15-class downstream task. The companion [site manifest](<ChickenAct site groups.csv>) uses the authors' [per-clip records](https://github.com/amirivojdan/ChickenVerse/blob/5a28f8db426c2fb93bdb7c4cb54b02bbb3b4e15f/stats/action_recognition/dataset_stats_per_clip.csv) and [farm mapping](https://github.com/amirivojdan/ChickenVerse/tree/5a28f8db426c2fb93bdb7c4cb54b02bbb3b4e15f#farms). The four-group protocol below is my proposed stricter location test. F01 and F05 are both JARTU research pens from different years. The remaining IDs represent different reported farm settings. Confirm physical farm independence with the authors before making a claim about four distinct sites.

| Hold out test_site_group | Paper IDs | Filename prefixes | Test clips | Remaining clips before label sampling |
|---|---|---|---:|---:|
| JARTU | F01 + F05 | F05 + F04 | 6,386 | 8,864 |
| F02 | F02 | F01 | 2,848 | 12,402 |
| F03 | F03 | F02 | 2,924 | 12,326 |
| F04 | F04 | F03 | 3,092 | 12,158 |

Use the test_site_group field to assign each clip to the test set exactly once. For comparison with the public benchmark, repeat separately with the five original paper_farm IDs. Keep the protocols separate in reports.

The metadata contain 15,250 unique clip paths. The path segment pooping maps to class defecation. There are 165 clips shorter than 16 frames. Apply the same deterministic frame sampling and padding rule in both arms. Source recording IDs are not explicit in the published CSV. Obtain them if possible for grouped development splits. Neighboring clips may overlap. Avoid random clip-level validation for model selection. The manifest contains labels and is only for evaluation and constructing the permitted labeled subsets.

## Measure both outcomes separately

1. **Matched label counts.** Start with 10% and 100% in each fold to check for a signal. For the full study use nested draws at 1%, 5%, 10%, 25%, 50% and 100% with at least three paired seeds. Use the same clips, initial classifier weights, batches and schedule within each comparison. Randomly order the training pool without looking at class labels for a realistic annotation simulation. Log missing classes. Prespecify training schedules or count any labels used to tune them against the budget. Keep the full test set fixed.
2. **Generalization.** Compare held-out macro-F1 at identical budgets. Report the paired difference at 10% as the planned primary comparison. Also report pooled out-of-fold macro-F1, each site's results, seed variation and per-class recall. F02 has no feeding examples. Mark that recall as unavailable, report predicted feeding false positives and compute per-site macro-F1 over classes present in that site's ground truth. Use all 15 classes in pooled evaluation.
3. **Label savings.** Before training, choose an acceptable gap from the original encoder's full-label score. For example, use two absolute macro-F1 points as a proposed margin. Find the smallest tested budget meeting that common target for each arm. Compare those budgets. If the baseline needs 50% and the adapted model needs 10%, that would be an 80% relative reduction in labels at that target. This example is hypothetical. Report actual counts and uncertainty. If no tested budget reaches the target, say so. This measures labeled clips, not annotation hours.
4. **Attribution.** If the poultry arm improves, add a control continued on unrelated videos with matched compute, updates and preprocessing. This separates the effect of poultry content from extra optimization. Measure pretraining cost separately. Replicate on a second backbone before generalizing the conclusion across models.

[PriVi Figure 5](https://openaccess.thecvf.com/content/CVPR2026/papers/Mueller_PriVi_Towards_a_General-Purpose_Video_Model_for_Primate_Behavior_in_CVPR_2026_paper.pdf#page=7) and [V-JEPA Table 7](https://arxiv.org/pdf/2404.08471#page=9) are the two priority methods references. The [completed comparison](docs/study-2026-12-17.md) used the two-point margin and the deduplicated cohort.
