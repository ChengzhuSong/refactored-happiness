# Handoff: Transform-Crello Poster Relationship Project

Generated: 2026-09-16

This note is meant for another coding assistant working in the same repo:

`/home/song/Projects/transform-crello`

## Research Goal

The project studies learned relationships between poster elements and attributes. The current framing is:

> Mask one text element attribute, reconstruct it from the remaining poster context, then interpret which other elements influence the prediction.

The two main target tasks are:

- **Size prediction**: predict tight visible-text bbox `width, height`.
- **Position prediction**: predict tight visible-text bbox `x, y` / center-normalized position, displayed back as bbox position.

The user cares less about just minimizing error and more about using the trained model to understand element relationships. Still, model performance must be strong enough to make interpretation credible.

## Current Best Data / Models

Use the tight visible-text bbox data:

- `data/crello/crello_train_elements_per_image_textae_tighttext.parquet`
- `data/crello/crello_test_elements_per_image_textae_tighttext.parquet`
- `data/crello/poster_input_train_textae_tighttext_*`
- `data/crello/poster_input_test_textae_tighttext_*`

Main checkpoints:

- Tight size model:
  - `checkpoints/textae_tightbbox_size_both_balanced_smoothl1_rawfont/best_epoch.pth`
- Tight position model:
  - `checkpoints/textae_tightbbox_pos_center_canvasnorm_balanced_smoothl1_rawfont/best_epoch.pth`

Important older non-tight checkpoints for comparison:

- `checkpoints/textae_maskgatefont_size_both_balanced_smoothl1/best_epoch.pth`
- `checkpoints/textae_maskgatefont_pos_center_canvasnorm_balanced_smoothl1/best_epoch.pth`

## Current Uncommitted Code Changes

`git status --short` currently shows:

- modified `scripts/prepare_poster_inputs.py`
- modified `scripts/visualize_rollout_poster.py`
- untracked `scripts/ablate_context_elements_maskedattr.py`
- untracked `scripts/evaluate_target_linear_baselines.py`
- untracked `scripts/tighten_text_bboxes_from_alpha.py`

Do not revert these unless the user explicitly asks.

## Tight vs Non-Tight BBox Comparison

Main comparison files:

- `evaluations/tight_bbox_visual_comparison/four_model_tight_vs_nontight_test_metrics.csv`
- `evaluations/tight_bbox_visual_comparison/four_model_tight_vs_nontight_test_mae_rmse_bias.csv`
- `evaluations/tight_bbox_visual_comparison/four_model_tight_vs_nontight_test_mae_rmse_bias.md`

Summary:

- Tight bbox slightly improves width and x.
- Tight bbox worsens height and y slightly.
- Overall position MAE is almost the same.
- Important caveat: tight vs non-tight have different ground-truth bbox definitions, so this is not a pure same-target comparison.

Useful visual example showing tight bbox is visually tighter:

- poster idx `519`, poster id `5931468d95a7a863ddcdcf58`, slot `3`, text `forever`
- standalone HTML:
  - `evaluations/tight_bbox_visual_comparison/less_than_6_elements/standalone_pos_rollout_tight_vs_nontight_less6_519_5931468d95a7a863ddcdcf58_slot3.html`

## Baseline Work

A new baseline evaluator was added:

- `scripts/evaluate_target_linear_baselines.py`

It evaluates ridge/linear baselines:

- `target_geometry`
- `target_geometry_font`
- `target_geometry_context`
- `target_geometry_font_context`

Rules:

- No slot index by default, because slot order is not semantically meaningful.
- Font is one-hot encoded, never used as a scalar ID.
- For size prediction, target `width/height` are not used as inputs.
- For position prediction, target `x/y` are not used as inputs.
- Context features avoid mean-other-text features. They use anchor-like features.

Context feature idea:

- Size context may use target visible `left/top` as an anchor, then nearest/largest text, alignment counts, directional counts.
- Position context cannot use target location, so it uses absolute context anchors such as largest/similar-size/topmost/bottommost/leftmost/rightmost other text.

Main summary files:

- `evaluations/target_linear_baselines_tightbbox/target_context_linear_vs_transformer_test_summary.csv`
- `evaluations/target_linear_baselines_tightbbox/target_context_linear_vs_transformer_test_summary.md`

Key test results:

| Task | Method | Avg MAE |
|---|---:|---:|
| size | target geometry | 0.0776 |
| size | target geometry + context | 0.0700 |
| size | target geometry + font + context | 0.0696 |
| size | full-context Transformer | 0.0329 |
| position | target geometry | 0.1750 |
| position | target geometry + context | 0.1638 |
| position | target geometry + font + context | 0.1645 |
| position | full-context Transformer | 0.0886 |

Interpretation:

- Handcrafted context improves over target-only geometry.
- Font one-hot adds little.
- Full-context Transformer is still far better, supporting the claim that learned poster context matters.

Baseline figures:

- `evaluations/target_linear_baselines_tightbbox/baseline_avg_mae_comparison.png`
- `evaluations/target_linear_baselines_tightbbox/baseline_avg_mae_comparison.pdf`
- `evaluations/target_linear_baselines_tightbbox/baseline_dim_mae_comparison.png`
- `evaluations/target_linear_baselines_tightbbox/baseline_dim_mae_comparison.pdf`

## Attention Rollout Samples

Fresh random-50 rollout samples were generated with seed `20260825`.

Size model:

- `evaluations/textae_tightbbox_size_both_balanced_smoothl1_rawfont/attention_train_random50_seed20260825`
- `evaluations/textae_tightbbox_size_both_balanced_smoothl1_rawfont/attention_test_random50_seed20260825`

Position model:

- `evaluations/textae_tightbbox_pos_center_canvasnorm_balanced_smoothl1_rawfont/attention_train_random50_seed20260825`
- `evaluations/textae_tightbbox_pos_center_canvasnorm_balanced_smoothl1_rawfont/attention_test_random50_seed20260825`

Each folder has:

- `index.html`
- `sample_manifest.csv`
- 50 HTML rollout overlays
- source rollout JSONL

Combined manifest:

- `evaluations/tight_bbox_visual_comparison/rollout_random50_seed20260825_manifest.csv`

## Ablation Work Already Done

Element-level ablation has already been done for:

- tight-bbox **size** model
- 50 random test targets
- seed `20260824`

Folder:

- `evaluations/textae_tightbbox_size_both_balanced_smoothl1_rawfont/ablation_test_random50`

Main files:

- `element_ablation_size_test_textae_tighttext_random50_seed20260824_sources.csv`
- `element_ablation_size_test_textae_tighttext_random50_seed20260824_targets.csv`
- `element_ablation_size_test_textae_tighttext_random50_seed20260824_summary.csv`
- `element_ablation_size_test_textae_tighttext_random50_relation_summary.csv`
- `attention_vs_ablation_size_random50_edges.csv`
- `attention_vs_ablation_size_random50_summary.csv`
- `attention_vs_ablation_size_random50_relation_summary.csv`

What ablation did:

1. Predict target text size normally.
2. Hide each other valid source element one at a time from the element-stage context.
3. Measure how much target predicted size changes.
4. Larger change means stronger functional influence.

Main ablation findings:

- 50 targets, 637 source ablations.
- Top-1 influential source is text in `76%` of cases.
- Nearest text appears in top-6 influential sources in `80%` of cases.
- Text source mean effect: `0.0099`.
- Non-text source mean effect: `0.0070`.
- Same-column mean effect: `0.0107`.
- Not-same-column mean effect: `0.0070`.

Attention vs ablation:

- Mean Spearman: `0.455`.
- Median Spearman: `0.493`.
- Mean Pearson: `0.528`.
- Top-1 exact agreement: `42%`.
- Top-6 overlap: `70.7%`.
- Ablation top-1 appears in attention top-6 in `92%` of cases.
- Attention top-1 appears in ablation top-6 in `86%` of cases.

Interpretation:

- Attention has high recall for functionally influential elements, but not perfect precision.
- Attention gives a broad contextual candidate set.
- Ablation gives functional sensitivity ranking.
- Agreement between both is strongest evidence of a robust learned relationship.

## Important Conceptual Distinction

Use this language:

- **Attention rollout**: contextual reference / where the model looks.
- **Ablation**: functional influence / what changes the output.
- **Attention + ablation agreement**: robust learned relation.

Avoid saying attention alone is causal.

## Natural Next Steps

1. Do ablation for the tight-bbox **position** model.
   - This is the main interpretation result still missing.
   - Ideally use 50 random test targets, similar to size ablation.
   - Existing script `scripts/ablate_context_elements_maskedattr.py` currently says it supports `--mask-attr size`; it likely needs to be extended for `pos`.

2. Make a compact paper table for baselines.
   - Prefer the `target_context_linear_vs_transformer_test_summary.md` table over a large figure.

3. For interpretation section, report:
   - Text vs non-text source effect.
   - Same-row/same-column source effect.
   - Nearest text in top-k rate.
   - Attention vs ablation correlations/overlap.

4. Use a few HTML examples:
   - one where attention and ablation agree
   - one where they disagree
   - tight bbox visual example poster 519 slot 3

Existing graph examples:

- agreement:
  - `evaluations/textae_tightbbox_size_both_balanced_smoothl1_rawfont/ablation_test_random50/attention_vs_ablation_graph_agreement_1476_5db2ba85abc8ea6d1c48520f_slot12.html`
- disagreement:
  - `evaluations/textae_tightbbox_size_both_balanced_smoothl1_rawfont/ablation_test_random50/attention_vs_ablation_graph_disagreement_185_58ab121e95a7a863ddcc75c1_slot6.html`

## Likely Paper Story

One possible narrative:

1. Train a masked-attribute Transformer over poster elements.
2. Use tight visible-text bbox and text autoencoder features for text elements.
3. Show the model outperforms target-only and handcrafted-context linear baselines.
4. Interpret learned relationships using attention rollout and element ablation.
5. Show that text, alignment, and local/column relationships are important for text-size reconstruction.
6. Claim attention and ablation are complementary:
   - attention identifies contextual candidates;
   - ablation identifies functional influence.

## Environment Notes

Default `python` may not have PyTorch/matplotlib. Use:

`/home/song/miniforge3/envs/test/bin/python`

when running model/evaluation scripts.

