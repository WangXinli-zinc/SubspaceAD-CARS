# Category-Adaptive PCA Rank Selection for Training-Free Few-Shot Industrial Anomaly Detection

A **reproduction and extension study** of
[**SubspaceAD: Training-Free Few-Shot Anomaly Detection via Subspace Modeling (CVPR 2026)**](https://openaccess.thecvf.com/content/CVPR2026/html/Lendering_SubspaceAD_Training-Free_Few-Shot_Anomaly_Detection_via_Subspace_Modeling_CVPR_2026_paper.html).

- **Original repository:** [CLendering/SubspaceAD](https://github.com/CLendering/SubspaceAD)
- **Original README:** [README_original.md](README_original.md)
- **License:** Apache License 2.0 (see [LICENSE](LICENSE))

## What this fork adds

SubspaceAD selects the PCA subspace dimensionality with a single global
cumulative explained-variance threshold (`--pca_ev`, default 0.99) applied to
every category. This study analyzes the limitation of that fixed threshold and
evaluates **category-adaptive rank selectors**, all training-free:

| Selector | `--pca_k_method` | Description |
|---|---|---|
| Fixed EV (baseline) | `ev` | Original SubspaceAD behavior |
| Participation Ratio | `pr` | Spectral heuristic, `(Σλ)² / Σλ²` |
| Marchenko–Pastur | `mp` | Noise-floor estimate of spectral bulk |
| **Pseudo-anomaly (ours)** | `pseudo` | CutPaste pseudo-anomalies + Leave-Images-Out evaluation; selects the candidate η maximizing a d-prime separability score subject to an out-of-sample AUROC constraint |

### Code changes

- `src/subspacead/core/kselect.py` — new rank selectors (EV / PR / MP / pseudo), pseudo-anomaly generation, Leave-Images-Out evaluation
- `src/subspacead/core/pca.py` — pr / mp branches in the two-pass streaming GPU PCA
- `src/subspacead/config.py` — new CLI args: `--pca_k_method`, `--pseudo_ev_grid`, `--pseudo_count`, `--pseudo_auroc_tau`, `--pseudo_patch_scale`
- `main.py` — run-name collision guard (per-category result dirs), multi-seed support

### Paper (course report)

LaTeX source, figures and compiled PDF of the reproduction & extension report:
[CVPR_Template-master/main.pdf](CVPR_Template-master/main.pdf)
(`main.tex`, `refs.bib`, `figs/`). Figures are generated from measured run logs;
experiment notes are in [WORKLOG.md](WORKLOG.md).

## Reproduction setup

Constrained hardware (Windows laptop, RTX 4050 6 GB), training-free inference only:
DINOv2-Base at 448² (instead of Giant at 672²), k=1-shot, `--layers=-1..-7`.

```bash
# Baseline (fixed eta)
uv run main.py --dataset_name mvtec_ad --dataset_path datasets/mvtec_ad \
  --model_ckpt facebook/dinov2-with-registers-base --image_res 448 --k_shot 1 \
  --aug_count 30 --pca_ev 0.99 --layers=-1,-2,-3,-4,-5,-6,-7 --seed 42

# Category-adaptive pseudo selector
uv run main.py --dataset_name mvtec_ad --dataset_path datasets/mvtec_ad \
  --model_ckpt facebook/dinov2-with-registers-base --image_res 448 --k_shot 1 \
  --aug_count 30 --pca_ev 0.99 --pca_k_method pseudo \
  --layers=-1,-2,-3,-4,-5,-6,-7 --seed 42
```

Datasets (MVTec-AD, VisA) are **not** redistributed here; download them from
their official sources and place them under `datasets/` (see the original
README for details).

## Results (summary, 3 seeds where available)

| Method | MVTec I-AUROC | VisA I-AUROC | Chosen rank k |
|---|---|---|---|
| Fixed η=0.99 | 0.9566 ± 0.0125 | 0.8815 ± 0.0081 | global |
| PR | 0.9007 ± 0.0055 | 0.7566 † | 11–22 |
| MP | 0.9546 ± 0.0157 | 0.8976 † | 641–708 |
| **Pseudo (ours)** | 0.9541 ± 0.0172 | 0.8842 ± 0.0060 | **1–720** |

† single seed (42). Failure cases and grid-saturation analysis are documented
in the paper (Sec. 5.5) and [WORKLOG.md](WORKLOG.md).

## Acknowledgements

This project builds on SubspaceAD by Lendering et al. (CVPR 2026), licensed
under Apache License 2.0. The LaTeX report uses the
[MCG-NKU CVPR Template](https://github.com/MCG-NKU/CVPR_Template).
DINOv2 is by Meta AI; datasets MVTec-AD and VisA by their respective authors.
