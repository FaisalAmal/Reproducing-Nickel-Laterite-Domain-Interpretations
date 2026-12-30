# Geochemistry-Anchored, Sequence-Constrained Nickel Laterite Domaining

Reference implementation for automated hard-boundary nickel laterite estimation domaining combining:

1. **Two-Pass Geochemical QA/QC (`src/source_qaqc.py`)**: Separates legitimate geological complexity (strictly enclosed `<= 3.0 m` corestones and ferruginous pockets preserved at full weight) from suspected label conflicts (gross weathering-index conflicts and `>= 2.0 m` shifted contacts quarantined before training), grounded in molar UMIA (Aiglsperger et al., 2016), wt.% IOL using total iron as Fe2O3(T) (Babechuk et al., 2014; adapted from Schellmann, 1986), and the Mg-discontinuity (Butt & Cluzel, 2013).
2. **Assay-Only Within-Hole Feature Engineering (`src/features.py`)**: Computes 104 strictly within-hole geochemical ratios, weathering indices, vertical moving windows, gradients, and depth/EOH context features with zero cross-hole spatial leakage.
3. **Exact Monotonic Viterbi Decoding (`src/viterbi.py`)**: Guarantees 100% stratigraphically valid, non-decreasing down-hole domain profiles (`0` backward stratigraphic reversals) for both **Native 3-Domain** (`LIM -> SAP -> BRK`) and **Native 5-Domain** (`OVB -> LIM -> SAP -> BSAP -> BRK`) schemas.
4. **Leak-Free Fold-Nested Semi-Supervised Silver Generalization & 1-SE Bootstrap Gate (`src/silver_generalizer.py`, `src/stat_gate.py`, `src/train_gold_plus_silver.py`)**: Harmonizes unlabeled exploration lithology logs without cross-fold leakage and gates promotion using the 1-SE rule plus paired drillhole-clustered bootstrap superiority and physical contact MAE guardrails.
5. **Deterministic 6-Rule Uncertainty Triage (`src/prediction_flags.py`, `src/predict.py`)**: Flags out-of-distribution intervals, missing core assays, Viterbi overrides, and ambiguous transition zones for risk-prioritized geologist review.

> **Data Confidentiality Notice:** Proprietary industrial drillhole assay datasets and pre-trained production `.joblib` weights are excluded from this repository due to commercial confidentiality agreements. A deterministic synthetic nickel laterite benchmark generator (`scripts/generate_synthetic_benchmark.py`) and end-to-end verification runner (`scripts/run_synthetic_demo.py`) are provided to verify every methodological component directly.

---

## Installation

**Python 3.11–3.12** is required for the exact pinned environment (tested on **Python 3.11.10**; `scipy==1.16.0` requires Python `>=3.11` and `numpy==1.26.4` provides prebuilt wheels through Python `3.12`). Install dependencies with:

```bash
pip install -r requirements.txt
```

Verify the core algorithms with the unit test suite:

```bash
pytest tests/test_pipeline.py
```

---

## Quickstart 1: Reproduce the End-to-End Workflow on the Synthetic Benchmark

Run the single-command synthetic verification pipeline (~1–2 minutes):

```bash
python scripts/run_synthetic_demo.py --out-dir outputs/synthetic_demo
```

This executes all six stages automatically:
1. Generates deterministic synthetic datasets (`gold_n3.csv`, `gold_n5.csv`, `portfolio_u.csv`, `blind_a.csv`, `blind_b.csv`) in `data/synthetic/`.
2. Runs Pass-1 Geochemical QA/QC and logs `CLEAN` / `VALID_COMPLEXITY` / `HUMAN_ERROR` counts.
3. Trains leak-free Leave-Projects-Out CV and Gold-Only bundles for Native 3 and Native 5 (`0` reversals).
4. Runs Experiments 1–3 (3-way QA/QC ablation, pointwise & smoothed-monotonic rule baselines, EOH ablation, and parameter sensitivity sweep).
5. Runs fold-nested silver labeling and the 1-SE paired bootstrap promotion gate on `portfolio_u.csv`.
6. Runs `src/predict.py` and `src/blind_eval.py` on `blind_a.csv` and `blind_b.csv`, writing interval predictions, collapsed `from–to` contacts, unsolved triage queues, meterage-weighted confusion matrices, and contained-Ni reconciliation tables to `outputs/synthetic_demo/`.

---

## Quickstart 2: Train & Predict on Your Own Drillhole Assay CSV

### Required & Optional Input Columns

Column names are matched case-insensitively. Negative analytical sentinels (e.g., `-99`, `-0.01`) are automatically converted to `NaN`, and elemental `Fe` is automatically converted to `Fe2O3` using `1.4297 * Fe` when `Fe2O3` is absent.

| Column | Required? | Notes |
| :--- | :---: | :--- |
| `hole_id` | **Required** | Unique drillhole identifier (alphanumeric prefix defines project cluster for LPO-CV). |
| `depth_from`, `depth_to` | **Required** | Interval top and bottom depths in meters (`depth_to > depth_from`). |
| `fe2o3` (or `fe`) | **Required** | Total iron as oxide (`wt%`) or elemental `Fe` (auto-converted via `1.4297 * Fe`). |
| `mgo`, `sio2`, `ni` | **Required** | Core laterite major oxides and nickel (`wt%`). |
| `al2o3`, `co`, `cao`, `cr2o3`, `mno` | Optional | Secondary oxides; XGBoost handles missing values natively. |
| `core_rec` (or `core_recovery`) | Optional | Core recovery on `0–1` or `0–100%` scale (auto-normalized to `0–1`). |
| `domain` | Training / Eval only | Target domain code: `LIM`/`SAP`/`BRK` (Native 3) or `OVB`/`LIM`/`SAP`/`BSAP`/`BRK` (Native 5). |
| `domain_logging` | Unlabeled Silver only | Raw field lithology log (`OB`, `LIM`, `FSAP`, `SAP`, `RSAP`, `CST`, `BRK`, etc.). |

All additional custom columns in your input CSV (e.g., `sample_id`, coordinates, geologist notes) are preserved untouched in `predict.py` outputs.

### Training

```bash
# Train leak-free Native 3 Gold-Only model
python src/train_native.py \
    --gold-csv path/to/your_gold_n3.csv \
    --schema native3 \
    --out-model outputs/models/native3_model.joblib \
    --out-dir outputs/train_n3

# Optional: Fold-nested Gold+Silver sweep with 1-SE + paired bootstrap promotion gate
python src/train_gold_plus_silver.py \
    --gold-n3-csv path/to/your_gold_n3.csv \
    --gold-n5-csv path/to/your_gold_n5.csv \
    --unlabeled-csv path/to/your_unlabeled_logging.csv \
    --out-dir outputs/silver_sweep \
    --model-dir outputs/models
```

### Production Inference

```bash
python src/predict.py \
    --input path/to/new_project_assays.csv \
    --output outputs/new_project_pred.csv \
    --schema native3 \
    --model outputs/models/native3_model.joblib
```

This creates three files:
- `outputs/new_project_pred.csv` — Interval-level predictions, probabilities, weathering indices (`umia`, `iol`), and triage flags (all original input columns preserved).
- `outputs/new_project_pred_contacts.csv` — Collapsed hard-boundary `from–to` domain intervals (`0` stratigraphic reversals).
- `outputs/new_project_pred_unsolved.csv` — Risk-prioritized QA/QC review queue (`CRITICAL` first) with explicit reason strings.

### External Blind Evaluation

```bash
python src/blind_eval.py \
    --blind-csv path/to/blind_deposit.csv \
    --schema both \
    --gold-model-n3 outputs/models/native3_gold_only_model.joblib \
    --prod-model-n3 outputs/models/native3_model.joblib \
    --gold-model-n5 outputs/models/native5_gold_only_model.joblib \
    --prod-model-n5 outputs/models/native5_model.joblib \
    --out-dir outputs/blind_eval
```

---

## Reproducibility & Implementation Details

| Component | Exact Implementation Behavior & Manuscript Alignment |
| :--- | :--- |
| **Core Recovery Scaling (`src/preprocessing.py`)** | Negative sentinels map to `NaN`. If the 95th percentile of finite values exceeds `2.0`, recovery is divided by `100.0` (auto-converting `0–100%` to fraction) and clipped to **`[0.0, 2.0]`** (accommodating minor `>100%` over-recovery logs). |
| **Exact Geochemical Ratios & Windowing (`src/features.py`)** | `fe2o3_mgo_ratio = log1p(max(Fe2O3,0)/(max(MgO,0)+0.1))`; `sio2_mgo_ratio = log1p(max(SiO2,0)/(max(MgO,0)+0.1))`; `fe2o3_sio2_ratio = log1p(max(Fe2O3,0)/(max(SiO2,0)+0.1))`; `ni_co_ratio = log1p(max(Ni,0)/(max(Co,0)+0.005))`; `weathering_idx = log1p(max(Fe2O3+Al0,0)/(max(MgO+SiO2,0)+0.1))`; plus 4 unlogged `+0.5`-offset ratios: `al2o3_fe2o3_ratio = Al2O3/(Fe2O3+0.5)`, `ni_fe2o3_ratio = Ni/(Fe2O3+0.5)`, `ni_mgo_ratio = Ni/(MgO+0.5)`, and `cao_mgo_ratio = CaO/(MgO+0.5)`. Missing `Al2O3` is substituted with `0.0` (`Al0`) in `weathering_idx`, `umia`, and `iol` (while missing `Fe2O3`, `SiO2`, or `MgO` propagates `NaN` to `umia`, and missing `Fe2O3` or `SiO2` propagates `NaN` to `iol`). Partial down-hole windows (`_segmented_window_mean` / `_segmented_cumsum_mean`) average over all finite observations inside the clipped within-hole slice `[max(hole_start, i + lag_start), min(hole_end, i + lag_end + 1)]` (returning `NaN` only if zero finite values exist). Single-row depth convention: a single `0–1 m` interval has `depth_mid = 0.5`, `hole_max_depth = 1.0`, **`rel_depth = 0.5`**, `dist_from_eoh = 0.5`, and **`rel_idx = 0.0`**. |
| **Boosting Rounds vs. Trees & CLI Flags (`train_native.py`, `train_gold_plus_silver.py`, `run_ablations.py`)** | Manuscript production & CV benchmarks fix **`300` multiclass boosting rounds** (producing `300 × 3 = 900` trees for Native 3 and `300 × 5 = 1,500` trees for Native 5) with no outer-fold early stopping, and **`220` inner Pass-2 OOF rounds**. All public training scripts—including non-baseline sensitivity sweeps in `run_ablations.py`—default `--inner-n-est 220` (capped at `--n-est`). Exact parser flags to match the study budget: `python src/train_native.py --fixed-n-est 300 --inner-n-est 220 ...`; `python src/train_gold_plus_silver.py --fixed-n-est 300 --inner-n-est 220 --n-boot 10000 ...`; `python src/run_ablations.py --n-est 300 --inner-n-est 220 --n-boot 10000 --seeds 42 101 202 303 404 ...`. For a clean-cache verification run, delete any cached `fold_nested_weights_*.npz` files in `--out-dir` before re-running. Note that `scripts/run_synthetic_demo.py` provides a self-contained synthetic benchmark demonstration, whereas the full industrial ESM tables (S3–S5, S8, S10, and paired S11) were generated on proprietary multi-deposit datasets using the study-specific drivers. |
| **QA/QC Rule Precedence (`src/source_qaqc.py`)** | Chemical rules (1–6) execute before backward-reversal detection (rule 7) under first-match semantics; `VALID_COMPLEXITY` checks whether any unflagged same-domain interval exists above and below (`<= 3.0 m`), and low-recovery protection evaluates run-mean `core_rec < 0.70` (`w = 0.5`). On monotonic Gold portfolios (`0` reversals), rule precedence affects `0` rows. `strictness_shift` perturbs UMIA, IOL, and MgO cutoffs simultaneously. |
| **Primary vs. Silver Viterbi (`src/viterbi.py`, `src/silver_generalizer.py`)** | Both decoders use add-one transition smoothing and clip probabilities at `1e-7`. Primary inference/CV decoding uses **`init_weight = 1.0`, `trans_weight = 0.25`** (`class_bias = None`, `prior_scale = 0.0`). Log-constrained silver generation uses **`init_weight = 0.5`, `trans_weight = 0.5`**, a finite `-25.0` emission penalty on disallowed states, a `0.25` sample-weight multiplier on ambiguous Native 5 `LIM` intervals (`0.25 < p_OVB <= 0.85`), and unconditionally quarantines `<EMPTY>`, `MISSING`, `VOID`, `NS`, `MT`, `TRP`, and any unmapped raw code (`w = 0.0`). |
| **Triage Criteria & Queue Evaluation (`src/prediction_flags.py`)** | `LOW_CONFIDENCE` thresholds the raw XGBoost probability of the Viterbi-decoded class (`p_chosen < 0.65`); `AMBIGUOUS_TRANSITION` thresholds top-2 margin (`p1 - p2 < 0.20`, implying `p1 < 0.60`); `VITERBI_OVERRULED_RAW` necessarily implies `p_chosen <= 0.50`; `NON_LATERITIC_AL_CLAY_COVER` requires `Al2O3 > 16%`, `MgO < 4%`, and `Ni < 0.35%` (or missing `Ni`). Separate triage `CHEM_INDEX_CONFLICT` rules (`src/prediction_flags.py:119-135`, distinct from Table 2 QA/QC): `OVB`/`LIM` (`UMIA < 15 & MgO > 10`), `BRK` (`(UMIA > 20 & MgO < 18) | (Ni > 1.0 & UMIA > 8)`), `SAP` limonite pocket (`UMIA > 60 & MgO < 2.5 & Fe2O3 > 45`), and `SAP` corestone (`UMIA < 4.5 & MgO > 35 & Ni < 0.35`, with **no `Fe2O3` cap**); **no separate `BSAP` conflict branch exists**. `evaluate_triage_capture_curves` ranks confidence by `1 - max(p)` (largest raw XGBoost class probability) and returns point estimates, exact matched-budget 2×2 Venn counts (`E & R & P`, `E & R & ~P`, `E & ~R & P`, `E & ~R & ~P`), distinct hole counts, full-ranking `AUECC_0_100pct`, and separate `fixed_prob_rule_exclusive`; both `compute_triage_enrichment` (`error_rate_enrichment_x`) and `evaluate_triage_capture_curves` (`enrichment_x`) return `None` (JSON `null`) when the unflagged error rate is `0.0`. `paired_triage_hole_bootstrap` computes paired drillhole-clustered 95% CIs and two-sided $p$-values for recall and precision differences between fixed queues. |
| **Statistical Gate & Fallbacks (`src/stat_gate.py`, `src/train_native.py`)** | Paired Wilcoxon tests filter to major projects (`min_rows = 100` in `stat_gate.py`; `50` in exploratory ablation helper) and average locally present classes; project bootstrap resamples all prefixes; two-sided bootstrap p-values are continuity-corrected and capped at `1.0`. Guardrail fallbacks (`n_paired_holes < 5` / `NaN` MAE) and `estimate_clean_transitions` `< 100` clean-hole **rows** fallback never triggered in any study run (`min_paired_holes >= 5,510`; `min_clean_hole_rows >= 145,263`). |

---

## Manuscript Table-to-Code Mapping

| Manuscript / ESM Table | Primary Implementation Module / Entrypoint | Output / Function Key |
| :--- | :--- | :--- |
| **Table 1** (Portfolio inventories & schemas) | [`src/preprocessing.py`](src/preprocessing.py), [`src/silver_generalizer.py`](src/silver_generalizer.py) | `load_and_clean_assays`, `load_unlabeled_logging_dedup` |
| **Table 2** (Two-Pass QA/QC tier definitions) | [`src/source_qaqc.py`](src/source_qaqc.py) | `compute_weathering_indices`, `run_source_qaqc`, `summarize_qaqc` |
| **Table 3 & S1** (104 within-hole features) | [`src/features.py`](src/features.py) | `build_features` |
| **Table 4, S2a–c, S3** (QA/QC tiers, CLR $D_M$, ablations & unsupervised filters) | [`src/source_qaqc.py`](src/source_qaqc.py), [`src/run_ablations.py`](src/run_ablations.py) | `compute_clr_mahalanobis`, `run_exp1_qaqc_and_baselines` |
| **Table 5 & S5** (Baselines, Viterbi decoding & prior-scaling sensitivity) | [`src/run_ablations.py`](src/run_ablations.py), [`src/viterbi.py`](src/viterbi.py) | `rule_based_predict`, `smooth_and_enforce_monotonic_rule`, `run_exp1_qaqc_and_baselines`, `compute_prior_scaling_bias`, `decode_dataset_viterbi` |
| **Table 6 & S6** (EOH feature ablation & threshold sensitivity) | [`src/run_ablations.py`](src/run_ablations.py) | `run_exp2_eoh_ablation`, `run_exp3_qaqc_sensitivity` |
| **Table 7, S7 & S8** (Silver bridging, fold-nested 1-SE gate & 5-seed stability) | [`src/silver_generalizer.py`](src/silver_generalizer.py), [`src/train_gold_plus_silver.py`](src/train_gold_plus_silver.py), [`src/stat_gate.py`](src/stat_gate.py) | `generate_silver_from_teacher`, `select_and_gate_silver_weight`, `across_fold_cv_se` |
| **Table 8, Table 9, S9 & S10** (Blind A/B transfer, meterage CM, missing-Ni & density proxy) | [`src/blind_eval.py`](src/blind_eval.py), [`src/metrics.py`](src/metrics.py) | `evaluate_blind_deposit`, `compute_metal_reconciliation`, `meterage_confusion_matrix` |
| **S4** (Synthetic contact-drag recall & control audit) | [`src/source_qaqc.py`](src/source_qaqc.py), [`src/train_native.py`](src/train_native.py), [`scripts/run_synthetic_demo.py`](scripts/run_synthetic_demo.py) | `run_source_qaqc`, `compute_fold_nested_pass2_weights` |
| **S11 & Fig. S1** (6-rule triage vs. matched-budget ranking 2×2 Venn & AUECC) | [`src/prediction_flags.py`](src/prediction_flags.py) | `diagnose_unsolved_intervals`, `compute_triage_enrichment`, `evaluate_triage_capture_curves`, `paired_triage_hole_bootstrap` |

---

## Manuscript-to-Code Mapping

| Manuscript Component (*Natural Resources Research*) | Implementation File |
| :--- | :--- |
| Schema normalization (`OVB`/`LIM`/`SAP`/`BSAP`/`BRK`), `Fe -> Fe2O3`, sentinel & `Core_Rec` cleaning | [`src/preprocessing.py`](src/preprocessing.py) |
| Two-Pass Geochemical QA/QC (UMIA, IOL, Mg-discontinuity, `<= 3.0 m` vertical enclosure, Pass-2 OOF) | [`src/source_qaqc.py`](src/source_qaqc.py) |
| 104 strictly within-hole assay, rolling-context, gradient, & EOH features | [`src/features.py`](src/features.py) |
| Exact 1D monotonic Viterbi decoding (`0` stratigraphic reversals) & `from–to` contact collapse | [`src/viterbi.py`](src/viterbi.py) |
| Interval, length-weighted, contact MAE, corestone bridging recall, meterage CM, & contained-Ni reconciliation | [`src/metrics.py`](src/metrics.py) |
| 6-rule deterministic uncertainty triage & error-rate enrichment | [`src/prediction_flags.py`](src/prediction_flags.py) |
| Leak-free nested LPO-CV + fold-nested Pass-2 training | [`src/train_native.py`](src/train_native.py) |
| Unlabeled field-logging `CST` bridging & log-constrained monotonic silver generation | [`src/silver_generalizer.py`](src/silver_generalizer.py) |
| Vectorized drillhole/project bootstrap, signed contact bias, Wilcoxon test, & 1-SE promotion gate | [`src/stat_gate.py`](src/stat_gate.py) |
| Fold-nested Gold+Silver sweep & frozen production bundling | [`src/train_gold_plus_silver.py`](src/train_gold_plus_silver.py) |
| External blind evaluation, dual cross-schema rollups (`BSAP->BRK` & `BSAP->SAP`), & `Al2O3` stratification | [`src/blind_eval.py`](src/blind_eval.py) |
| Production inference CLI (predictions, contacts, unsolved queue) | [`src/predict.py`](src/predict.py) |
| Consolidated Experiments 1–3 (3-way QA/QC, pointwise & smoothed-monotonic baselines, multi-seed, EOH, sensitivity) | [`src/run_ablations.py`](src/run_ablations.py) |
| Synthetic nickel laterite benchmark & end-to-end verification demo | [`scripts/generate_synthetic_benchmark.py`](scripts/generate_synthetic_benchmark.py), [`scripts/run_synthetic_demo.py`](scripts/run_synthetic_demo.py) |
| Fast unit test suite | [`tests/test_pipeline.py`](tests/test_pipeline.py) |

---

## Citation

If you use this codebase in academic or applied work, please cite the accompanying manuscript (also provided in [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{faisal2026laterite_domaining,
  author  = {Faisal and Putra P, Yudhistrian Rosaviansa and Wirana, M. Renda},
  title   = {Reproducing Historical Nickel Laterite Domain Interpretations from Drillhole Assays: Geochemical QA/QC Guardrails, Monotonic Sequence Decoding, and Uncertainty Triage},
  journal = {Natural Resources Research},
  year    = {2026},
  note    = {DOI pending}
}
```

---

## License

Released under the [MIT License](LICENSE).
