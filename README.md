# SpecSleep: Interpretable Sleep Staging From Single-Lead ECG Through EEG-Distilled Spectral Concepts

Official code repository to reproduce the experiments, tables, and figures of:

> **SpecSleep: Interpretable Sleep Staging From Single-Lead ECG Through EEG-Distilled Spectral Concepts**  
> Trong-Nghia Nguyen, Van-Thong Huynh, Hong-Hai Nguyen, and Thien Van Luong  
> *IEEE Journal of Biomedical and Health Informatics* (submitted, 2026)

## Overview

SpecSleep is a single-lead electrocardiogram (ECG) sleep staging framework built around an interpretable concept bottleneck. During training on polysomnography recordings, a shared beat-token and ECG-derived respiration (EDR) CNN-BiGRU encoder learns to estimate the log-band powers of the five electroencephalogram (EEG) frequency bands that define clinical sleep stages (delta 0.5-4 Hz, theta 4-8 Hz, alpha 8-12 Hz, sigma 12-15 Hz, and beta 15-30 Hz), each paired with a learned heteroscedastic uncertainty, alongside a regularized four-dimensional residual channel. A standalone MLP stage head predicts five AASM sleep stages strictly from the estimated EEG concepts and the residual channel, and four-class probabilities (Wake, Light, Deep, REM) are obtained by summing N1 and N2. At test time, SpecSleep runs exclusively on single-lead ECG while exposing physiologically grounded spectral concept estimates, calibrated uncertainty intervals, and intervenable bottleneck representations.

## Installation

Python 3.11 and a CUDA-capable GPU (tested with PyTorch 2.5.1 + CUDA 12.1 on an NVIDIA RTX 3060 12 GB) are recommended.

```bash
git clone https://github.com/nghianguyen7171/SpecSleep.git
cd SpecSleep
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Datasets

All five polysomnography cohorts are publicly available from their original repositories (no clinical recordings are distributed in this repository):

1. **PhysioNet/CinC Challenge 2018** (development $n=831$, internal test $n=147$): https://physionet.org/content/challenge-2018/
2. **Haaglanden Medisch Centrum (HMC) Sleep Staging Database** (external $n=146$): https://physionet.org/content/hmc-sleep-staging/
3. **ISRUC-Sleep Subgroup I** (external $n=100$): https://sleeptight.isr.uc.pt/
4. **CAP Sleep Database** (external $n=98$): https://physionet.org/content/capslpdb/
5. **St. Vincent's University Hospital / UCD Sleep Apnea Database (UCDDB)** (external $n=24$): https://physionet.org/content/ucddb/

Fixed subject-level development/test split and external cohort manifests (public dataset record identifiers only) are provided in `splits/cinc2018_split.csv` and `splits/external_cohorts.csv`.

Place downloaded raw datasets under `data/raw/{cinc2018,hmc,isruc,cap,ucddb}/` (or pass `--data-dir /path/to/data`). For the ECG-CPC comparator in Table II, download the upstream encoder (`github.com/AI4HealthUOL/ecg-fm-benchmarking`, commit `238409835ef55358a10bbc3459dfa9aaa91ad5e5`) and its CC BY 4.0 checkpoint (`last_11597276.ckpt`, Figshare article 30192604, file 58173919).

## Preprocessing

Assuming per-recording extracted ECG arrays (`ecg.npy`), epoch grids (`labels.csv`), and channel metadata (`meta.json`) under `data/interim/<cohort>/<record_id>/`, extract beat tokens, 150 s beat windows, and five-band EEG spectral concepts:

```bash
# 1. R-peak detection (chunked XQRS + parabolic refinement), beat classification, and 150 s windows
python scripts/01_prepare_data.py --step beats --cohorts cinc2018 hmc isruc cap ucddb --workers 8

# 2. Five-band Welch EEG concepts (training targets on CinC dev; reference concepts on test/external cohorts)
python scripts/01_prepare_data.py --step concepts --cohorts cinc2018 hmc isruc cap ucddb --workers 8
```

## Training

All training uses strictly the 831 CinC 2018 development subjects (`splits/cinc2018_split.csv`, `split == "dev"`).

```bash
# Train 5-seed final checkpoints on all 831 CinC dev subjects
python scripts/02_train.py --mode final --model specsleep --seeds 0 1 2 3 4
python scripts/02_train.py --mode final --model specsleep_lr_high --seeds 0 1 2 3 4
python scripts/02_train.py --mode final --model cnn_bigru_edr --seeds 0 1 2 3 4

# Run 5-fold cross-validation for Table IV ablations (seeds 0, 1, 2)
for variant in specsleep_lr_high no_eeg no_edr no_residual free_residual delta_only mse; do
    python scripts/02_train.py --mode cv --model "$variant" --seeds 0 1 2 --folds 0 1 2 3 4 --save-oof
done

# Quick 2-epoch smoke test (1 fold, 1 seed)
python scripts/02_train.py --mode cv --model specsleep --folds 0 --seeds 0 --max-epochs 2
```

## Evaluation From Pretrained Checkpoints

Protocol 1 comparators correspond to the comparators developed under the first protocol in the paper; Protocol 2 denotes SpecSleep, SpecSleep-λr↑ and CNN-BiGRU+EDR.

Download the checkpoint and OOF archives attached to the GitHub Release and extract them into `checkpoints/`:

```bash
tar -xzf specsleep_checkpoints_protocol2.tar.gz -C checkpoints/
tar -xzf specsleep_checkpoints_comparators.tar.gz -C checkpoints/
tar -xzf specsleep_ablation_oof.tar.gz -C checkpoints/
tar -xzf specsleep_dev_oof_tradeoff.tar.gz -C checkpoints/
```

Run evaluation across all five test cohorts and generate all tables, figures, and Fig. 1 data panels:

```bash
# Evaluate Protocol 2 models, Protocol 1 comparators, and Table IV ablations
# (pass --ecgcpc-repo-dir and --ecgcpc-upstream-ckpt for the ECG-CPC comparator)
python scripts/03_evaluate.py \
    --data-dir data \
    --checkpoint-dir checkpoints \
    --output-dir outputs \
    --include-comparators \
    --ablation-oof-dir checkpoints/ablation_oof

# Generate Tables I-IV and Supplementary Table S1 (.csv and .tex)
python scripts/04_make_tables.py --data-dir data --output-dir outputs

# Generate Fig. 1(a, c) data panels, Fig. 2(a-d), Fig. 3(a-d), Fig. 4(a-d), and Supplementary Fig. S1
python scripts/05_make_figures.py \
    --data-dir data \
    --checkpoint-dir checkpoints \
    --output-dir outputs \
    --ablation-oof-dir checkpoints/ablation_oof
```

### Illustrative Night Selection

Illustrative recordings are selected deterministically from the CinC 2018 internal test cohort (`n=147`) using `specsleep` seed 0: within each ectopic burden stratum (`low` < 1%, `high` >= 5%), the script selects the recording whose four-class $\kappa_4$ is closest to the stratum median (lexicographic tie-break on public record ID). This yields public CinC 2018 recordings `tr03-0256` (low ectopic burden, 0.19%, $\kappa_4 = 0.572$) and `tr10-0704` (high ectopic burden, 6.11%, $\kappa_4 = 0.450$). Recording `tr10-0704` is used for Fig. 1(a), Fig. 1(c), Fig. 3(d), and Fig. 4(d) (as `tr03-0256` contains zero N3 epochs), while `tr03-0256` is additionally exported in the diagnostic beat-attribution panel (`c5_gk`, not shown in the paper). For the 150 s window panels (Fig. 1(a) and the additional diagnostic panels `a5_eeg`, `a6_welch`, `c5_gk`), the script selects the first N2 window with zero unknown beats and at least one ectopic beat (`tr10-0704` epoch 95; `tr03-0256` epoch 149). For the 60 min intervention window (Fig. 4(d) and the standalone diagnostic panel `c4_intervention`), the script selects the N2-to-N3 transition entering the longest N3 bout (`tr10-0704` epoch 528, window `[468, 588)`). All exported plots remain strictly anonymous (no record identifiers are drawn on figures).

## Command to Paper Mapping

| Command | Output files | Paper Table / Figure |
|---|---|---|
| `scripts/01_prepare_data.py` | `data/processed/`, `data/concepts/`, `data/eval_concepts/` | Input pipeline (Methods) |
| `scripts/02_train.py --mode final` | `checkpoints/protocol2/<model>/seed{0..4}/model.pt` | Final 5-seed models |
| `scripts/02_train.py --mode cv --save-oof` | `outputs/oof/<variant>/seed{0..2}/fold{0..4}.npz` | Table IV ablations |
| `scripts/03_evaluate.py --include-comparators --ablation-oof-dir ...` | `outputs/metrics/*.csv` | All primary, secondary, post hoc Acc4, and hypothesis metrics |
| `scripts/04_make_tables.py` | `outputs/paper_tables/tab_cohorts.{csv,tex}` | Table I |
| `scripts/04_make_tables.py` | `outputs/paper_tables/tab_main.{csv,tex}` | Table II |
| `scripts/04_make_tables.py` | `outputs/paper_tables/tab_hyp_compact.{csv,tex}` | Table III |
| `scripts/04_make_tables.py` | `outputs/paper_tables/tab_ablation.{csv,tex}` | Table IV |
| `scripts/04_make_tables.py` | `outputs/paper_tables/tabS1_secondary.{csv,tex}` | Supplementary Table S1 |
| `scripts/05_make_figures.py` | `outputs/paper_figures/fig1_panels/{a1_ecg,a2_tachogram,a3_tokens,a4_edr}.{pdf,png}` | Fig. 1(a) data panels |
| `scripts/05_make_figures.py` | `outputs/paper_figures/fig1_panels/{c1_hypnogram,c2_delta}.{pdf,png}` | Fig. 1(c) data panels |
| `scripts/05_make_figures.py` | `outputs/paper_figures/fig1_panels/{a5_eeg,a6_welch,a7_concepts_night,c3_concepts,c4_intervention,c5_gk}.{pdf,png}` | Additional diagnostic panels (not shown in the paper) |
| `scripts/05_make_figures.py` | `outputs/paper_figures/fig2_staging.{pdf,png}` | Fig. 2(a-d) |
| `scripts/05_make_figures.py` | `outputs/paper_figures/fig3_concepts.{pdf,png}` | Fig. 3(a-d) |
| `scripts/05_make_figures.py` | `outputs/paper_figures/fig4_faithfulness.{pdf,png}` | Fig. 4(a-d) |
| `scripts/05_make_figures.py` | `outputs/paper_figures/figS1_burden.{pdf,png}` | Supplementary Fig. S1 |

## Hardware and Estimated Runtime

All experiments were run on a single workstation with an NVIDIA RTX 3060 (12 GB VRAM) and 64 GB RAM:

- Beat detection and tokenization (1,346 recordings, 8 CPU workers): ~15 min
- Five-band EEG concept extraction (1,346 recordings, 8 CPU workers): ~8 min
- Final 5-seed training (`specsleep`, 33 epochs x 5 seeds on 831 dev subjects): ~1.1 GPU hours (~13 min/seed)
- Final 5-seed training (`cnn_bigru_edr`, 23 epochs x 5 seeds): ~0.7 GPU hours (~8 min/seed)
- Table IV ablations (6 variants x 5 folds x 3 seeds): ~20 GPU hours total
- Protocol 2 checkpoint inference across all 5 test cohorts (515 subjects x 3 models x 5 seeds): ~4 min on GPU
- Evaluation metrics, tables, and figures: ~2 min on CPU

## Citation

```bibtex
@article{nguyen2026specsleep,
  title   = {SpecSleep: Interpretable Sleep Staging From Single-Lead ECG Through EEG-Distilled Spectral Concepts},
  author  = {Nguyen, Trong-Nghia and Huynh, Van-Thong and Nguyen, Hong-Hai and Luong, Thien Van},
  journal = {IEEE Journal of Biomedical and Health Informatics},
  year    = {2026},
  note    = {Submitted}
}
```

## License

This project is released under the MIT License (see [LICENSE](LICENSE)).

## Contact

For questions regarding the paper or code, please contact the corresponding author:  
Thien Van Luong (thienlv@neu.edu.vn), Business AI Lab, Faculty of Data Science and Artificial Intelligence, College of Technology, National Economics University, Hanoi 11600, Vietnam.
