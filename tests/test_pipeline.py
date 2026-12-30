"""Fast Unit Test Suite for the Nickel Laterite Domaining Pipeline (< 10 seconds).

Covers:
  1. `test_fe_to_fe2o3_and_sentinels` : Fe -> Fe2O3 (1.4297x) conversion, negative sentinels -> NaN, Core_Rec scaling.
  2. `test_viterbi_zero_reversals`    : Exact monotonic Viterbi zero-reversal guarantee on random probabilities.
  3. `test_qaqc_enclosure_vs_error`   : Enclosed <=3.0 m corestone (VALID_COMPLEXITY) vs thick/EOH mismatch (HUMAN_ERROR).
  4. `test_triage_rules`              : Deterministic 6-rule uncertainty triage triggers.
  5. `test_predict_preserves_columns` : End-to-end `predict_file` column preservation, contacts, and unsolved export.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import build_features
from metrics import stratigraphic_reversal_stats
from prediction_flags import diagnose_unsolved_intervals
from predict import predict_file
from preprocessing import (
    ASSAY_COLUMNS,
    DOMAIN_ORDER_3,
    DOMAIN_ORDER_5,
    FE_TO_FE2O3,
    load_and_clean_assays,
)
from source_qaqc import run_source_qaqc
from viterbi import (
    collapse_to_contacts,
    decode_dataset_viterbi,
    estimate_monotonic_log_transitions,
)


def test_fe_to_fe2o3_and_sentinels(tmp_path: Path) -> None:
    """Verify stoichiometric Fe -> Fe2O3 (1.4297x), negative sentinels -> NaN, and Core_Rec scaling."""
    csv_path = tmp_path / "fe_sentinel.csv"
    df_in = pd.DataFrame({
        "hole_id": ["H01", "H01", "H01", "H01"],
        "depth_from": [0.0, 1.0, 2.0, 3.0],
        "depth_to": [1.0, 2.0, 3.0, 4.0],
        "fe": [40.0, 15.0, -99.0, 6.0],
        "mgo": [1.5, -99.0, 22.0, 40.0],
        "sio2": [10.0, 34.0, 38.0, -0.5],
        "ni": [1.1, 2.0, 1.8, 0.25],
        "al2o3": [6.0, 2.5, 2.0, 0.9],
        "core_rec": [95.0, 88.0, 55.0, 100.0],
        "domain": ["LIM", "SAP", "SAP", "BRK"],
    })
    df_in.to_csv(csv_path, index=False)

    cleaned = load_and_clean_assays(str(csv_path), require_target=True, schema="native3")
    assert np.isclose(cleaned.loc[0, "fe2o3"], 40.0 * FE_TO_FE2O3, rtol=1e-4)
    assert np.isclose(cleaned.loc[1, "fe2o3"], 15.0 * FE_TO_FE2O3, rtol=1e-4)
    assert np.isnan(cleaned.loc[2, "fe2o3"])
    assert np.isnan(cleaned.loc[1, "mgo"])
    assert np.isnan(cleaned.loc[3, "sio2"])
    # 0-100% Core_Rec normalized automatically to 0-1 scale
    assert np.isclose(cleaned.loc[2, "core_rec"], 0.55, atol=1e-4)
    assert list(cleaned["target"]) == [0, 1, 1, 2]
    # Verify prefix extraction supports both delimiter and concatenated hole IDs
    from preprocessing import extract_project_prefix
    prefs = list(extract_project_prefix(pd.Series(["P3A_0001", "P3B-0012", "SITE0045", "SITE0045_A"])))
    assert prefs == ["P3A", "P3B", "SITE", "SITE"]


def test_viterbi_zero_reversals() -> None:
    """Verify exact monotonic Viterbi produces 0 backward transitions on random probabilities."""
    rng = np.random.default_rng(123)
    for n_cls in (3, 5):
        n_holes = 25
        hole_ids = np.concatenate([[f"H{h:03d}"] * 20 for h in range(n_holes)])
        y_mono = np.concatenate([np.sort(rng.integers(0, n_cls, size=20)) for _ in range(n_holes)])
        log_init, log_trans = estimate_monotonic_log_transitions(hole_ids, y_mono, n_classes=n_cls)

        # Chaotic random probabilities simulating severe alternating interbeds / noise
        raw = rng.dirichlet(np.ones(n_cls), size=len(hole_ids)).astype(np.float32)
        decoded = decode_dataset_viterbi(hole_ids, raw, log_init, log_trans, trans_weight=0.25)

        rev = stratigraphic_reversal_stats(hole_ids, decoded)
        assert rev["total_backward_transitions"] == 0
        assert rev["holes_with_ge1_reversal"] == 0
        assert rev["stratigraphic_validity_pct"] == 100.0

        # Check contact collapse retains contiguous depths cleanly
        dom_order = DOMAIN_ORDER_3 if n_cls == 3 else DOMAIN_ORDER_5
        df_c = pd.DataFrame({
            "hole_id": hole_ids,
            "depth_from": np.tile(np.arange(20, dtype=float), n_holes),
            "depth_to": np.tile(np.arange(1, 21, dtype=float), n_holes),
            "pred_domain": [dom_order[int(v)] for v in decoded],
        })
        contacts = collapse_to_contacts(df_c, domain_col="pred_domain")
        assert len(contacts) >= n_holes
        assert np.all(contacts["thickness"] > 0.0)


def test_qaqc_enclosure_vs_error() -> None:
    """Verify <=3.0 m enclosed corestone -> VALID_COMPLEXITY, while EOH/thick mismatch -> HUMAN_ERROR."""
    # Hole 1: Clean LIM -> SAP with a 2 m enclosed fresh-peridotite corestone inside SAP -> BRK
    h1 = pd.DataFrame({
        "hole_id": ["H_ENCLOSED"] * 10,
        "depth_from": np.arange(0, 10, dtype=float),
        "depth_to": np.arange(1, 11, dtype=float),
        "core_rec": [0.95] * 10,
        "fe2o3": [58.0, 56.0, 22.0, 20.0, 8.2, 8.4, 19.0, 17.0, 8.5, 8.3],
        "mgo":   [1.2,  1.5,  18.0, 21.0, 40.5, 41.0, 22.0, 24.0, 39.5, 40.2],
        "sio2":  [9.0,  10.0, 36.0, 37.0, 42.5, 42.8, 38.0, 39.0, 42.2, 42.5],
        "al2o3": [6.5,  6.0,  2.5,  2.2,  0.9,  0.8,  2.0,  1.8,  0.9,  0.8],
        "ni":    [1.1,  1.2,  2.1,  2.0,  0.25, 0.24, 1.9,  1.8,  0.26, 0.25],
        "domain_3": ["LIM", "LIM", "SAP", "SAP", "SAP", "SAP", "SAP", "SAP", "BRK", "BRK"],
    })

    # Hole 2: Thick 4 m unenclosed bedrock chemistry mislabeled as LIM at EOH -> HUMAN_ERROR
    h2 = pd.DataFrame({
        "hole_id": ["H_ERROR"] * 6,
        "depth_from": np.arange(0, 6, dtype=float),
        "depth_to": np.arange(1, 7, dtype=float),
        "core_rec": [0.95] * 6,
        "fe2o3": [58.0, 57.0, 8.3, 8.2, 8.4, 8.1],
        "mgo":   [1.2,  1.4,  40.0, 40.5, 41.0, 40.8],
        "sio2":  [9.0,  9.5,  42.5, 42.8, 42.2, 42.6],
        "al2o3": [6.5,  6.2,  0.9,  0.8,  0.9,  0.8],
        "ni":    [1.1,  1.2,  0.24, 0.25, 0.23, 0.24],
        "domain_3": ["LIM", "LIM", "LIM", "LIM", "LIM", "LIM"],
    })

    # Hole 3: Unenclosed 2 m low-recovery (Core_Rec=0.50) anomaly -> BOUNDARY_REVIEW (weight=0.5)
    h3 = pd.DataFrame({
        "hole_id": ["H_LOWREC"] * 5,
        "depth_from": np.arange(0, 5, dtype=float),
        "depth_to": np.arange(1, 6, dtype=float),
        "core_rec": [0.95, 0.95, 0.95, 0.50, 0.50],
        "fe2o3": [58.0, 56.0, 22.0, 8.3, 8.4],
        "mgo":   [1.2,  1.5,  19.0, 40.2, 40.5],
        "sio2":  [9.0,  10.0, 36.0, 42.5, 42.8],
        "al2o3": [6.5,  6.0,  2.4,  0.9,  0.8],
        "ni":    [1.1,  1.2,  2.0,  0.24, 0.25],
        "domain_3": ["LIM", "LIM", "SAP", "SAP", "SAP"],
    })

    df_all = pd.concat([h1, h2, h3], ignore_index=True)
    qaqc = run_source_qaqc(df_all, domain_col="domain_3", domain_order=DOMAIN_ORDER_3, low_rec_weight=0.5)

    # Corestone rows 4 and 5 in H_ENCLOSED must be VALID_COMPLEXITY with weight 1.0
    h1_q = qaqc[qaqc["hole_id"] == "H_ENCLOSED"].reset_index(drop=True)
    assert h1_q.loc[4, "qaqc_tier"] == "VALID_COMPLEXITY"
    assert h1_q.loc[5, "qaqc_tier"] == "VALID_COMPLEXITY"
    assert np.isclose(h1_q.loc[4, "qaqc_weight"], 1.0)

    # Thick EOH mislabeled LIM rows 2..5 in H_ERROR must be HUMAN_ERROR with weight 0.0
    h2_q = qaqc[qaqc["hole_id"] == "H_ERROR"].reset_index(drop=True)
    assert all(h2_q.loc[2:5, "qaqc_tier"] == "HUMAN_ERROR")
    assert all(h2_q.loc[2:5, "qaqc_weight"] == 0.0)

    # Low-recovery <=3m unenclosed anomaly rows 3..4 in H_LOWREC must be LOW_CORE_REC_COMPLEXITY (weight=0.5)
    h3_q = qaqc[qaqc["hole_id"] == "H_LOWREC"].reset_index(drop=True)
    assert all(h3_q.loc[3:4, "qaqc_tier"] == "VALID_COMPLEXITY")
    assert all(h3_q.loc[3:4, "qaqc_reason"].str.startswith("LOW_CORE_REC_COMPLEXITY"))
    assert all(np.isclose(h3_q.loc[3:4, "qaqc_weight"], 0.5))


def test_triage_rules() -> None:
    """Verify MISSING_CORE_ASSAY, NON_LATERITIC_AL_CLAY_COVER, LOW_CONFIDENCE, AMBIGUOUS_TRANSITION, and VITERBI_OVERRULED_RAW."""
    df = pd.DataFrame({
        "hole_id": ["H1"] * 5,
        "depth_from": [0.0, 1.0, 2.0, 3.0, 4.0],
        "depth_to": [1.0, 2.0, 3.0, 4.0, 5.0],
        "fe2o3": [24.0, np.nan, 32.0, 20.0, 8.5],
        "mgo":   [1.5,  np.nan, 10.0, 20.0, 40.0],
        "sio2":  [38.0, 35.0,   30.0, 38.0, 42.5],
        "al2o3": [22.0, 5.0,    3.5,  2.0,  0.9],
        "ni":    [0.18, 1.2,    1.4,  2.1,  0.25],
        "cao":   [0.2,  0.2,    0.2,  0.2,  0.5],
    })
    probs = np.array([
        [0.92, 0.06, 0.02],  # Row 0: Al-clay cover (high conf LIM, but Al2O3>16, MgO<4, Ni<0.35)
        [0.90, 0.08, 0.02],  # Row 1: Missing Fe2O3 + MgO -> MISSING_CORE_ASSAY (CRITICAL)
        [0.52, 0.45, 0.03],  # Row 2: LOW_CONFIDENCE (<0.65) + AMBIGUOUS_TRANSITION (margin 0.07 < 0.20)
        [0.10, 0.85, 0.05],  # Row 3: Clean SAP
        [0.05, 0.15, 0.80],  # Row 4: Raw argmax=BRK(2), but Viterbi forced to SAP(1) -> VITERBI_OVERRULED_RAW
    ], dtype=np.float32)
    pred_int = np.array([0, 0, 0, 1, 1], dtype=np.int8)

    diag = diagnose_unsolved_intervals(df, probs, pred_int, DOMAIN_ORDER_3, low_conf_threshold=0.65)

    assert "NON_LATERITIC_AL_CLAY_COVER" in diag.loc[0, "unsolved_reason"]
    assert "MISSING_CORE_ASSAY" in diag.loc[1, "unsolved_reason"]
    assert diag.loc[1, "unsolved_severity"] == "CRITICAL"
    assert "LOW_CONFIDENCE" in diag.loc[2, "unsolved_reason"]
    assert "AMBIGUOUS_TRANSITION" in diag.loc[2, "unsolved_reason"]
    assert not bool(diag.loc[3, "unsolved_flag"])
    assert "VITERBI_OVERRULED_RAW" in diag.loc[4, "unsolved_reason"]


def test_predict_preserves_columns(tmp_path: Path) -> None:
    """Verify `predict_file` preserves all extra input columns and produces valid contacts & unsolved CSVs."""
    rng = np.random.default_rng(7)
    rows = []
    for h in range(1, 7):
        for d in range(12):
            dom = "LIM" if d < 4 else ("SAP" if d < 9 else "BRK")
            fe = 58.0 if dom == "LIM" else (22.0 if dom == "SAP" else 8.5)
            mg = 1.5 if dom == "LIM" else (20.0 if dom == "SAP" else 40.0)
            si = 10.0 if dom == "LIM" else (36.0 if dom == "SAP" else 42.5)
            ni = 1.1 if dom == "LIM" else (2.0 if dom == "SAP" else 0.25)
            al = 6.5 if dom == "LIM" else (2.2 if dom == "SAP" else 0.9)
            rows.append({
                "hole_id": f"TST_{h:03d}",
                "depth_from": float(d),
                "depth_to": float(d + 1),
                "fe2o3": fe + rng.normal(0, 0.8),
                "mgo": mg + rng.normal(0, 0.5),
                "sio2": si + rng.normal(0, 0.5),
                "ni": ni + rng.normal(0, 0.05),
                "al2o3": al + rng.normal(0, 0.2),
                "co": 0.08,
                "cao": 0.2,
                "cr2o3": 1.2,
                "mno": 0.4,
                "domain": dom,
                "custom_sample_id": f"S_{h}_{d}",
                "geologist_note": "ok",
            })
    # Inject one Al-clay row so `_unsolved.csv` is guaranteed non-empty
    rows[0]["al2o3"] = 22.0
    rows[0]["mgo"] = 1.0
    rows[0]["ni"] = 0.15

    in_csv = tmp_path / "mini_input.csv"
    pd.DataFrame(rows).to_csv(in_csv, index=False)

    # Fit a tiny 10-tree CPU bundle
    df_tr = load_and_clean_assays(str(in_csv), require_target=True, schema="native3")
    X_tr, fnames = build_features(df_tr)
    y_tr = df_tr["target"].to_numpy(dtype=np.int8)
    clf = xgb.XGBClassifier(
        n_estimators=10, max_depth=3, learning_rate=0.2, objective="multi:softprob",
        num_class=3, tree_method="hist", device="cpu", random_state=42, verbosity=0,
    )
    clf.fit(X_tr[fnames], y_tr)
    li, lt = estimate_monotonic_log_transitions(df_tr["hole_id"].to_numpy(), y_tr, n_classes=3)

    model_path = tmp_path / "mini_n3.joblib"
    joblib.dump({
        "schema": "native3",
        "model": clf,
        "feature_names": fnames,
        "assay_columns": ASSAY_COLUMNS,
        "fe_to_fe2o3_factor": FE_TO_FE2O3,
        "domain_order": DOMAIN_ORDER_3,
        "viterbi": {"log_init": li, "log_trans": lt, "trans_weight": 0.25, "init_weight": 1.0},
    }, model_path)

    out_csv = tmp_path / "mini_pred.csv"
    out_df, contacts_df, unsolved_df = predict_file(
        input_csv=str(in_csv), output_csv=str(out_csv), schema="native3", model_path=str(model_path),
    )

    assert out_csv.exists()
    assert (tmp_path / "mini_pred_contacts.csv").exists()
    assert (tmp_path / "mini_pred_unsolved.csv").exists()
    assert "custom_sample_id" in out_df.columns
    assert "geologist_note" in out_df.columns
    assert len(out_df) == len(rows)
    assert len(contacts_df) >= 6
    assert len(unsolved_df) >= 1
    assert "NON_LATERITIC_AL_CLAY_COVER" in unsolved_df["unsolved_reason"].str.cat(sep=" | ")

    # Zero reversals in predicted output
    dmap = {d: i for i, d in enumerate(DOMAIN_ORDER_3)}
    rev = stratigraphic_reversal_stats(out_df["hole_id"].to_numpy(), out_df["pred_domain"].map(dmap).to_numpy())
    assert rev["total_backward_transitions"] == 0


def test_diagnostic_helpers() -> None:
    """Verify CLR-Mahalanobis (df=5), prior-scaled Viterbi hook, triage capture curves, and across-fold SE."""
    from prediction_flags import evaluate_triage_capture_curves
    from source_qaqc import compute_clr_mahalanobis
    from stat_gate import across_fold_cv_se
    from viterbi import compute_prior_scaling_bias

    # 1. Across-fold CV SE (Hastie et al., 2009)
    af = across_fold_cv_se([0.85, 0.87, 0.89, 0.91, 0.93])
    assert af["n_folds"] == 5
    assert np.isclose(af["mean"], 0.89, atol=1e-5)
    assert np.isclose(af["se"], np.std([0.85, 0.87, 0.89, 0.91, 0.93], ddof=1) / np.sqrt(5), atol=1e-5)

    # 2. Prior-scaling helper & zero-reversal guarantee with prior_scale=1.0
    rng = np.random.default_rng(99)
    y_imbal = np.array([0] * 60 + [1] * 30 + [2] * 10, dtype=np.int8)
    bias = compute_prior_scaling_bias(y_imbal, n_classes=3, alpha=1.0)
    assert bias[2] > bias[1] > bias[0]  # rarer class gets larger positive -log(pi) adjustment

    h_ids = np.repeat([f"H{i:02d}" for i in range(5)], 10)
    y_mono = np.concatenate([np.sort(rng.integers(0, 3, size=10)) for _ in range(5)])
    li, lt = estimate_monotonic_log_transitions(h_ids, y_mono, n_classes=3)
    probs = rng.dirichlet(np.ones(3), size=50).astype(np.float32)
    log_priors = np.log(np.array([0.6, 0.3, 0.1]))
    dec_raw = decode_dataset_viterbi(h_ids, probs, li, lt, prior_scale=0.0, log_priors=log_priors)
    dec_ps = decode_dataset_viterbi(h_ids, probs, li, lt, prior_scale=1.0, log_priors=log_priors)
    assert stratigraphic_reversal_stats(h_ids, dec_raw)["total_backward_transitions"] == 0
    assert stratigraphic_reversal_stats(h_ids, dec_ps)["total_backward_transitions"] == 0

    # 3. Compositional CLR-Mahalanobis distance (df = 5) separates extreme outlier cleanly
    n_c = 120
    df_c = pd.DataFrame({
        "domain_3": ["LIM"] * n_c,
        "fe2o3": rng.normal(55.0, 2.0, n_c).clip(10.0),
        "mgo": rng.normal(1.5, 0.3, n_c).clip(0.1),
        "sio2": rng.normal(12.0, 1.5, n_c).clip(1.0),
        "al2o3": rng.normal(6.0, 0.6, n_c).clip(0.2),
        "ni": rng.normal(1.1, 0.1, n_c).clip(0.05),
        "co": rng.normal(0.08, 0.01, n_c).clip(0.005),
    })
    # Inject extreme fresh bedrock outlier labeled as LIM
    df_c.loc[0, ["fe2o3", "mgo", "sio2", "al2o3", "ni", "co"]] = [8.5, 40.0, 42.5, 0.9, 0.25, 0.01]
    dm = compute_clr_mahalanobis(df_c, domain_col="domain_3")
    assert dm.notna().all()
    assert dm.iloc[0] > 4.53  # far exceeds chi2_5 99.9% threshold
    assert float(dm.iloc[1:].median()) < 3.0

    # 4. Triage capture curves & rule-family ablation
    df_t = pd.DataFrame({
        "hole_id": ["H1"] * 6,
        "depth_from": np.arange(6, dtype=float),
        "depth_to": np.arange(1, 7, dtype=float),
        "fe2o3": [24.0, 56.0, 32.0, 20.0, 21.0, 8.5],
        "mgo":   [1.5,  1.4,  10.0, 20.0, 22.0, 40.0],
        "sio2":  [38.0, 10.0, 30.0, 38.0, 37.0, 42.5],
        "al2o3": [22.0, 6.0,  3.5,  2.0,  2.1,  0.9],
        "ni":    [0.18, 1.1,  1.4,  2.0,  1.9,  0.25],
        "cao":   [0.2,  0.2,  0.2,  0.2,  0.2,  0.4],
    })
    p_t = np.array([
        [0.92, 0.06, 0.02],  # Al-clay error caught exclusively by geochem rule
        [0.95, 0.04, 0.01],
        [0.52, 0.45, 0.03],  # Low-confidence / margin error
        [0.05, 0.90, 0.05],
        [0.04, 0.92, 0.04],
        [0.02, 0.06, 0.92],
    ], dtype=np.float32)
    pred_t = np.array([0, 0, 0, 1, 1, 2], dtype=np.int8)
    true_t = np.array([1, 0, 1, 1, 1, 2], dtype=np.int8)
    tc = evaluate_triage_capture_curves(df_t, p_t, pred_t, true_t, DOMAIN_ORDER_3)
    assert tc["six_rule_triage"]["errors_captured"] == 2
    assert tc["fixed_prob_rule_exclusive"]["n_errors"] == 1
    assert tc["rule_family_ablation"]["fixed_prob_rule_exclusive_errors"] == 1
    assert 0.0 <= tc["baselines"]["pure_confidence_1_minus_maxp"]["AUECC_0_100pct"] <= 1.0


def test_qaqc_reversal_precedence() -> None:
    """Verify exact implemented first-match rule precedence on synthetic reversals."""
    # Hole A: SAP -> LIM reversal with low recovery (0.50) where chemical rule fires first
    df_a = pd.DataFrame({
        "hole_id": ["A", "A"],
        "depth_from": [0.0, 1.0],
        "depth_to": [1.0, 2.0],
        "fe2o3": [15.0, 15.0],
        "mgo": [25.0, 25.0],
        "sio2": [39.0, 39.0],
        "ni": [1.1, 1.1],
        "core_rec": [1.0, 0.5],
        "domain_3": ["SAP", "LIM"],
    })
    qa = run_source_qaqc(df_a, domain_col="domain_3", domain_order=DOMAIN_ORDER_3, low_rec_weight=0.5)
    assert qa.loc[1, "qaqc_tier"] == "VALID_COMPLEXITY"
    assert np.isclose(qa.loc[1, "qaqc_weight"], 0.5)

    # Hole B: LIM -> SAP -> LIM (chem-flagged) -> LIM where separated same-domain flanks enclose row 2
    df_b = pd.DataFrame({
        "hole_id": ["B"] * 4,
        "depth_from": [0.0, 1.0, 2.0, 3.0],
        "depth_to": [1.0, 2.0, 3.0, 4.0],
        "fe2o3": [55.0, 15.0, 15.0, 55.0],
        "mgo": [1.0, 25.0, 25.0, 1.0],
        "sio2": [6.0, 39.0, 39.0, 6.0],
        "ni": [1.0, 1.1, 1.1, 1.0],
        "core_rec": [1.0, 1.0, 1.0, 1.0],
        "domain_3": ["LIM", "SAP", "LIM", "LIM"],
    })
    qb = run_source_qaqc(df_b, domain_col="domain_3", domain_order=DOMAIN_ORDER_3, low_rec_weight=0.5)
    assert qb.loc[2, "qaqc_tier"] == "VALID_COMPLEXITY"
    assert np.isclose(qb.loc[2, "qaqc_weight"], 1.0)


def test_silver_mt_and_unmapped_quarantined() -> None:
    """Verify `MT` and any unsupported/unmapped raw logging code receive weight 0.0."""
    from silver_generalizer import INVALID_LOG_CODES, generate_silver_from_teacher

    assert "MT" in INVALID_LOG_CODES

    df_u = pd.DataFrame({
        "hole_id": ["U1"] * 4,
        "depth_from": [0.0, 1.0, 2.0, 3.0],
        "depth_to": [1.0, 2.0, 3.0, 4.0],
        "fe2o3": [55.0, 55.0, 55.0, 55.0],
        "mgo": [1.0, 1.0, 1.0, 1.0],
        "sio2": [6.0, 6.0, 6.0, 6.0],
        "ni": [1.0, 1.0, 1.0, 1.0],
        "al2o3": [6.0, 6.0, 6.0, 6.0],
        "core_rec": [1.0, 1.0, 1.0, 1.0],
        "domain_logging_clean": ["LIM", "MT", "UNSUPPORTED_CODE", "LIM"],
    })
    probs = np.tile(np.array([[0.90, 0.05, 0.05]], dtype=np.float32), (4, 1))
    li, lt = estimate_monotonic_log_transitions(
        np.array(["T1", "T1", "T1"]), np.array([0, 0, 0], dtype=np.int8), n_classes=3
    )
    _, w_sil, tier_sil, _ = generate_silver_from_teacher(
        df_u, probs, li, lt, schema="native3", trans_weight=0.25
    )
    # Valid LIM rows keep weight 1.0; MT and arbitrary unmapped codes are strictly quarantined (w=0.0)
    assert np.isclose(w_sil[0], 1.0)
    assert np.isclose(w_sil[1], 0.0) and tier_sil[1] == "HUMAN_ERROR"
    assert np.isclose(w_sil[2], 0.0) and tier_sil[2] == "HUMAN_ERROR"
    assert np.isclose(w_sil[3], 1.0)


def test_triage_exact_matched_budget_venn() -> None:
    """Verify 3-row LIM case where 6-rule queue R and matched-budget ranking P select identical row (0 unique)."""
    from prediction_flags import evaluate_triage_capture_curves

    df_3 = pd.DataFrame({
        "hole_id": ["H1", "H1", "H1"],
        "depth_from": [0.0, 1.0, 2.0],
        "depth_to": [1.0, 2.0, 3.0],
        "fe2o3": [55.0, 55.0, 55.0],
        "mgo": [1.0, 1.0, 1.0],
        "sio2": [6.0, 6.0, 6.0],
        "al2o3": [6.0, 6.0, 6.0],
        "ni": [np.nan, 1.0, 1.0],  # Row 0 triggers MISSING_CORE_ASSAY (not LOW_CONFIDENCE since p=0.70)
        "cao": [0.2, 0.2, 0.2],
    })
    probs_3 = np.array([
        [0.70, 0.20, 0.10],
        [0.93, 0.06, 0.01],
        [0.97, 0.02, 0.01],
    ], dtype=np.float32)
    pred_3 = np.array([0, 0, 0], dtype=np.int8)
    true_3 = np.array([1, 0, 0], dtype=np.int8)  # Only row 0 is an error

    res = evaluate_triage_capture_curves(df_3, probs_3, pred_3, true_3, DOMAIN_ORDER_3)
    venn = res["baselines"]["pure_confidence_1_minus_maxp"]["matched_budget_error_venn_2x2"]
    # Exact 2x2 matched-budget Venn: both queues select row 0 -> 1 shared, 0 unique to R, 0 unique to P!
    assert venn == {
        "E_and_R_and_P": 1,
        "E_and_R_and_notP": 0,
        "E_and_notR_and_P": 0,
        "E_and_notR_and_notP": 0,
    }
    # Separately named fixed-probability-rule exclusive count still records 1 (since p=0.70 >= 0.65)
    assert res["fixed_prob_rule_exclusive"]["n_errors"] == 1


def test_single_row_depth_and_paired_triage_bootstrap() -> None:
    """Verify single-row 0-1 m relative depth (0.5) & index (0.0), and paired triage hole bootstrap."""
    from prediction_flags import paired_triage_hole_bootstrap

    # 1. Single 0-1 m interval hole depth convention
    df_1 = pd.DataFrame({
        "hole_id": ["H_SINGLE"],
        "depth_from": [0.0],
        "depth_to": [1.0],
        "ni": [1.2],
        "co": [0.08],
        "fe2o3": [52.0],
        "mgo": [1.5],
        "al2o3": [np.nan],  # tests missing Al2O3 -> 0.0 fallback in weathering_idx/umia/iol
        "sio2": [11.0],
        "cao": [0.2],
        "cr2o3": [1.1],
        "mno": [0.4],
    })
    X_1, fnames = build_features(df_1)
    assert len(fnames) == 104
    assert np.isclose(X_1.loc[0, "rel_depth"], 0.5, atol=1e-6)
    assert np.isclose(X_1.loc[0, "rel_idx"], 0.0, atol=1e-6)
    assert np.isfinite(X_1.loc[0, "weathering_idx"])
    assert np.isfinite(X_1.loc[0, "umia"])
    assert np.isfinite(X_1.loc[0, "iol"])

    # 2. Paired triage hole bootstrap: queue R catches all 10 errors across 10 holes, P catches 5
    h_ids = np.repeat([f"H{i:02d}" for i in range(10)], 2)
    y_true = np.tile([0, 1], 10).astype(np.int8)
    y_pred = np.tile([1, 1], 10).astype(np.int8)  # even rows (10 rows) are errors
    mask_r = np.tile([True, False], 10)
    mask_p = np.array([True, False] * 5 + [False, True] * 5)
    pb = paired_triage_hole_bootstrap(h_ids, y_true, y_pred, mask_r, mask_p, n_boot=500, seed=42)
    assert pb["n_holes"] == 10
    assert np.isclose(pb["delta_recall_R_minus_P_pp"], 50.0, atol=1e-2)
    assert pb["delta_recall_ci95_pp"][0] > 0.0
    assert np.isclose(pb["delta_precision_R_minus_P_pp"], 50.0, atol=1e-2)


def test_triage_enrichment_zero_denominator_returns_none() -> None:
    """Verify error-rate enrichment returns None (valid JSON null) when solved error rate is 0.0."""
    from prediction_flags import compute_triage_enrichment, evaluate_triage_capture_curves

    df_z = pd.DataFrame({
        "hole_id": ["H1", "H1", "H1", "H1"],
        "depth_from": [0.0, 1.0, 2.0, 3.0],
        "depth_to": [1.0, 2.0, 3.0, 4.0],
        "fe2o3": [55.0, 54.0, 20.0, 8.5],
        "mgo": [1.2, 1.4, 21.0, 40.0],
        "sio2": [9.0, 10.0, 37.0, 42.5],
        "al2o3": [6.0, 5.8, 2.0, 0.9],
        "ni": [1.1, 1.2, 2.0, 0.25],
        "cao": [0.2, 0.2, 0.2, 0.3],
    })
    probs_z = np.array([
        [0.52, 0.45, 0.03],  # Flagged (LOW_CONFIDENCE + AMBIGUOUS_TRANSITION)
        [0.95, 0.04, 0.01],  # Solved
        [0.04, 0.92, 0.04],  # Solved
        [0.02, 0.05, 0.93],  # Solved
    ], dtype=np.float32)
    pred_z = np.array([0, 0, 1, 2], dtype=np.int8)

    # Case 1: Only error is in the flagged row -> solved error rate == 0.0
    true_flagged_err = np.array([1, 0, 1, 2], dtype=np.int8)
    enr1 = compute_triage_enrichment(df_z, probs_z, pred_z, true_flagged_err, DOMAIN_ORDER_3)
    assert enr1["solved_error_rate_pct"] == 0.0
    assert enr1["error_rate_enrichment_x"] is None
    assert '"error_rate_enrichment_x": null' in json.dumps(enr1, allow_nan=False)

    tc1 = evaluate_triage_capture_curves(df_z, probs_z, pred_z, true_flagged_err, DOMAIN_ORDER_3)
    assert tc1["six_rule_triage"]["enrichment_x"] is None
    assert '"enrichment_x": null' in json.dumps(tc1, allow_nan=False)

    # Case 2: Zero errors anywhere -> solved error rate == 0.0
    enr2 = compute_triage_enrichment(df_z, probs_z, pred_z, pred_z.copy(), DOMAIN_ORDER_3)
    assert enr2["total_errors"] == 0
    assert enr2["error_rate_enrichment_x"] is None
    json.dumps(enr2, allow_nan=False)
