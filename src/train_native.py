"""Leak-Free Two-Pass QA/QC-Cleaned Training for Native 3-Domain and Native 5-Domain Schemas.

Zero-Leakage Nested Leave-Projects-Out Cross-Validation (LPO-CV):
  1. Nested Early Stopping (or matched fixed n_estimators): Outer validation folds (`va_idx`)
     are NEVER passed to `eval_set`. Early stopping uses an inner project-grouped split inside
     `tr_idx` ONLY, followed by refitting on 100% of outer training projects.
  2. Fold-Nested Pass-2 OOF Consensus Filtering: Inside every outer fold, Pass-1 geochemical
     QA/QC + an inner project-grouped OOF consensus pass run strictly inside `tr_idx`.
  3. Primary All-Row Outer CV Reporting: Reports ALL unfiltered outer-fold Gold rows as the
     primary benchmark alongside secondary QA/QC-clean diagnostics, with fixed Viterbi
     `trans_weight = 0.25`.
  4. Caches fold-nested training weight masks (`fold_nested_weights_{schema}.npz`) so
     downstream Gold+Silver CV sweeps and ablations reuse identical leak-free folds.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupKFold

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import build_features
from metrics import evaluate_multiclass
from preprocessing import (
    ASSAY_COLUMNS,
    DOMAIN_ORDER_3,
    DOMAIN_ORDER_5,
    FE_TO_FE2O3,
    load_and_clean_assays,
)
from source_qaqc import run_source_qaqc, summarize_qaqc
from viterbi import decode_dataset_viterbi, estimate_monotonic_log_transitions


def detect_xgb_device() -> str:
    """Return 'cuda' if GPU histogram training is available, otherwise 'cpu'."""
    try:
        X_tiny = np.random.randn(64, 4).astype(np.float32)
        y_tiny = np.random.randint(0, 3, size=64)
        clf = xgb.XGBClassifier(
            n_estimators=2,
            tree_method="hist",
            device="cuda",
            objective="multi:softprob",
            num_class=3,
            verbosity=0,
        )
        clf.fit(X_tiny, y_tiny)
        return "cuda"
    except Exception:
        return "cpu"


def fit_xgb_safe(
    params: dict,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray | None = None,
    eval_set: list | None = None,
) -> xgb.XGBClassifier:
    """Fit XGBClassifier on configured device, falling back gracefully to CPU hist on VRAM error."""
    fit_kw = {"verbose": False}
    if w_tr is not None:
        fit_kw["sample_weight"] = w_tr
    if eval_set is not None:
        fit_kw["eval_set"] = eval_set
    try:
        clf = xgb.XGBClassifier(**params)
        clf.fit(X_tr, y_tr, **fit_kw)
        return clf
    except xgb.core.XGBoostError as exc:
        if params.get("device") == "cuda":
            print(f"    [CUDA fallback -> CPU hist due to: {str(exc).splitlines()[0]}]")
            cpu_params = {**params, "device": "cpu"}
            clf = xgb.XGBClassifier(**cpu_params)
            clf.fit(X_tr, y_tr, **fit_kw)
            return clf
        raise


def fit_xgb_nested_early_stopping(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    groups_tr: np.ndarray,
    n_classes: int,
    device: str,
    seed: int = 42,
    max_estimators: int = 450,
    min_estimators: int = 120,
    early_stopping_rounds: int = 30,
    learning_rate: float = 0.06,
    fixed_n_estimators: int | None = None,
    X_extra: np.ndarray | None = None,
    y_extra: np.ndarray | None = None,
    w_extra: np.ndarray | None = None,
) -> tuple[xgb.XGBClassifier, int]:
    """Fit XGBoost using strictly nested project-grouped inner early stopping (zero outer-fold leakage)."""
    base_params = dict(
        max_depth=7,
        learning_rate=learning_rate,
        subsample=0.8,
        colsample_bytree=0.75,
        min_child_weight=20,
        reg_alpha=0.5,
        reg_lambda=2.0,
        objective="multi:softprob",
        num_class=n_classes,
        eval_metric="mlogloss",
        tree_method="hist",
        max_bin=256,
        device=device,
        n_jobs=-1,
        random_state=seed,
    )

    if fixed_n_estimators is not None:
        best_iter = int(fixed_n_estimators)
    else:
        uniq_g = np.unique(groups_tr)
        if len(uniq_g) >= 3:
            n_in = min(5, len(uniq_g))
            igkf = GroupKFold(n_splits=n_in)
            in_tr, in_va = next(igkf.split(X_tr, y_tr, groups=groups_tr))
            if X_extra is not None and len(X_extra) > 0:
                X_in_fit = np.vstack([X_tr[in_tr], X_extra])
                y_in_fit = np.concatenate([y_tr[in_tr], y_extra])
                w_in_fit = np.concatenate([w_tr[in_tr], w_extra])
            else:
                X_in_fit = X_tr[in_tr]
                y_in_fit = y_tr[in_tr]
                w_in_fit = w_tr[in_tr]

            in_params = {
                **base_params,
                "n_estimators": max_estimators,
                "early_stopping_rounds": early_stopping_rounds,
            }
            clf_in = fit_xgb_safe(
                in_params,
                X_in_fit,
                y_in_fit,
                w_in_fit,
                eval_set=[(X_tr[in_va], y_tr[in_va])],
            )
            best_iter = int(np.clip(int(clf_in.best_iteration) + 1, min_estimators, max_estimators))
            del clf_in, X_in_fit, y_in_fit, w_in_fit
            gc.collect()
        else:
            best_iter = 260

    if X_extra is not None and len(X_extra) > 0:
        X_full = np.vstack([X_tr, X_extra])
        y_full = np.concatenate([y_tr, y_extra])
        w_full = np.concatenate([w_tr, w_extra])
    else:
        X_full = X_tr
        y_full = y_tr
        w_full = w_tr

    final_params = {**base_params, "n_estimators": best_iter}
    clf = fit_xgb_safe(final_params, X_full, y_full, w_full, eval_set=None)
    if X_extra is not None and len(X_extra) > 0:
        del X_full, y_full, w_full
        gc.collect()
    return clf, best_iter


def compute_fold_nested_pass2_weights(
    df_tr: pd.DataFrame,
    X_tr_np: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    domain_col: str,
    domain_order: list[str],
    device: str,
    max_corestone_thickness_m: float = 3.0,
    low_rec_weight: float = 0.5,
    strictness_shift: float = 0.0,
    oof_error_min_thickness_m: float = 2.0,
    inner_n_splits: int = 4,
    inner_n_estimators: int = 200,
    seed: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly fold-nested Pass-1 + Pass-2 OOF consensus QA/QC weights inside `df_tr` ONLY."""
    n_classes = len(domain_order)
    q_s1 = run_source_qaqc(
        df_tr,
        domain_col=domain_col,
        domain_order=domain_order,
        max_corestone_thickness_m=max_corestone_thickness_m,
        low_rec_weight=low_rec_weight,
        strictness_shift=strictness_shift,
    )
    w_s1 = q_s1["qaqc_weight"].to_numpy(dtype=np.float32)

    n_proj = int(len(np.unique(groups_tr)))
    k_in = min(inner_n_splits, n_proj)
    if k_in < 2:
        return w_s1, q_s1["qaqc_tier"].to_numpy()

    inner_oof = np.zeros((len(df_tr), n_classes), dtype=np.float32)
    igkf = GroupKFold(n_splits=k_in)

    for infold, (itr, iva) in enumerate(igkf.split(X_tr_np, y_tr, groups=groups_tr), start=1):
        itr_keep = itr[w_s1[itr] > 0.0]
        params = dict(
            n_estimators=inner_n_estimators,
            max_depth=7,
            learning_rate=0.07,
            subsample=0.8,
            colsample_bytree=0.75,
            min_child_weight=20,
            reg_alpha=0.5,
            reg_lambda=2.0,
            objective="multi:softprob",
            num_class=n_classes,
            eval_metric="mlogloss",
            tree_method="hist",
            max_bin=256,
            device=device,
            n_jobs=-1,
            random_state=seed + infold,
        )
        clf = fit_xgb_safe(params, X_tr_np[itr_keep], y_tr[itr_keep], w_s1[itr_keep], eval_set=None)
        inner_oof[iva] = clf.predict_proba(X_tr_np[iva]).astype(np.float32)
        del clf
        gc.collect()

    q_p2 = run_source_qaqc(
        df_tr,
        domain_col=domain_col,
        domain_order=domain_order,
        max_corestone_thickness_m=max_corestone_thickness_m,
        low_rec_weight=low_rec_weight,
        strictness_shift=strictness_shift,
        oof_probs=inner_oof,
        oof_error_min_thickness_m=oof_error_min_thickness_m,
    )
    return (
        q_p2["qaqc_weight"].to_numpy(dtype=np.float32),
        q_p2["qaqc_tier"].to_numpy(),
    )


def estimate_clean_transitions(
    hole_ids: np.ndarray,
    y_true: np.ndarray,
    weights: np.ndarray,
    n_classes: int,
    smoothing: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate monotonic log-transitions using only QA/QC-passed holes (zero HUMAN_ERROR intervals)."""
    err_holes = set(hole_ids[weights <= 0.0])
    keep = ~np.isin(hole_ids, list(err_holes)) if err_holes else np.ones(len(hole_ids), dtype=bool)
    if keep.sum() < 100:
        keep = np.ones(len(hole_ids), dtype=bool)
    return estimate_monotonic_log_transitions(hole_ids[keep], y_true[keep], n_classes=n_classes, smoothing=smoothing)


def _plot_qaqc_diagnostics(qaqc_df: pd.DataFrame, schema: str, out_png: Path) -> None:
    """Plot UMIA vs MgO and UMIA vs Ni showing CLEAN, preserved VALID_COMPLEXITY, and HUMAN_ERROR."""
    plt.style.use("seaborn-v0_8-whitegrid")
    rng = np.random.default_rng(42)

    clean = qaqc_df[qaqc_df["qaqc_tier"] == "CLEAN"]
    if len(clean) > 25000:
        clean = clean.iloc[rng.choice(len(clean), 25000, replace=False)]
    valid_c = qaqc_df[qaqc_df["qaqc_tier"] == "VALID_COMPLEXITY"]
    if len(valid_c) > 6000:
        valid_c = valid_c.iloc[rng.choice(len(valid_c), 6000, replace=False)]
    herr = qaqc_df[qaqc_df["qaqc_tier"] == "HUMAN_ERROR"]
    if len(herr) > 6000:
        herr = herr.iloc[rng.choice(len(herr), 6000, replace=False)]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    for ax, xcol, xlabel, xlim in [
        (axes[0], "mgo", "MgO (%)", (0, 46)),
        (axes[1], "ni", "Ni (%)", (0, 4.0)),
    ]:
        ax.scatter(clean[xcol], clean["umia"], s=3, alpha=0.18, color="#718096", label=f"CLEAN (n={int((qaqc_df['qaqc_tier']=='CLEAN').sum()):,})")
        ax.scatter(valid_c[xcol], valid_c["umia"], s=12, alpha=0.65, color="#3182ce", label=f"VALID_COMPLEXITY (n={int((qaqc_df['qaqc_tier']=='VALID_COMPLEXITY').sum()):,})")
        ax.scatter(herr[xcol], herr["umia"], s=16, alpha=0.80, color="#e53e3e", marker="x", label=f"HUMAN_ERROR quarantined (n={int((qaqc_df['qaqc_tier']=='HUMAN_ERROR').sum()):,})")
        ax.axhline(60, color="#d69e2e", linestyle="--", lw=1.0, alpha=0.7)
        ax.axhline(15, color="#2f855a", linestyle="--", lw=1.0, alpha=0.7)
        ax.set_xlim(*xlim)
        ax.set_ylim(0, 100)
        ax.set_xlabel(xlabel, fontsize=10.5)
        ax.set_ylabel("Molar UMIA (Aiglsperger et al., 2016)", fontsize=10.5)
        ax.set_title(f"{schema.upper()} QA/QC Separation: UMIA vs {xlabel}", fontsize=11)
        ax.legend(fontsize=8.5, loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def train_native_schema_with_qaqc(
    csv_path: Path,
    schema: str,
    out_model_path: Path,
    out_dir: Path,
    device: str = "auto",
    fixed_n_estimators: int | None = None,
    low_rec_weight: float = 0.5,
    inner_n_estimators: int = 220,
    save_plots: bool = True,
) -> dict:
    """Train leak-free LPO-CV + final Gold-Only production bundle for `native3` or `native5`."""
    t0 = time.time()
    if device == "auto":
        device = detect_xgb_device()

    domain_order = DOMAIN_ORDER_3 if schema == "native3" else DOMAIN_ORDER_5
    domain_col = "domain_3" if schema == "native3" else "domain_5"
    n_classes = len(domain_order)
    trans_w = 0.25

    print(f"\n{'='*80}")
    print(f"LEAK-FREE NESTED QA/QC NATIVE TRAINING: {schema.upper()} ({' -> '.join(domain_order)})")
    print(f"{'='*80}")

    df = load_and_clean_assays(str(csv_path), require_target=True, schema=schema)
    n_holes = int(df["hole_id"].nunique())
    n_proj = int(df["project_prefix"].nunique())
    print(f"Loaded {len(df):,} intervals | {n_holes:,} holes | {n_proj} projects")

    X, feature_names = build_features(df)
    X_np = X[feature_names].to_numpy(dtype=np.float32)
    y = df["target"].to_numpy(dtype=np.int8)
    hole_ids = df["hole_id"].to_numpy()
    depth_to = df["depth_to"].to_numpy()
    lengths = np.maximum((df["depth_to"] - df["depth_from"]).to_numpy(dtype=np.float64), 0.0)
    groups = df["project_prefix"].to_numpy()
    print(f"Built {len(feature_names)} strictly within-hole assay features.")

    n_splits = min(5, n_proj)
    gkf = GroupKFold(n_splits=n_splits)
    folds = list(gkf.split(X_np, y, groups=groups))

    oof_probs = np.zeros((len(df), n_classes), dtype=np.float32)
    oof_vit = np.empty(len(df), dtype=np.int8)
    best_iters: list[int] = []
    fold_weights_store: dict[str, np.ndarray] = {}
    fold_stats: list[dict] = []

    print(f"\n[Leak-Free Outer {n_splits}-Fold LPO-CV] Fold-nested Pass-2 QA/QC + nested early stopping...")
    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        tf = time.time()
        df_tr = df.iloc[tr_idx].reset_index(drop=True)
        w_tr_fold, _ = compute_fold_nested_pass2_weights(
            df_tr=df_tr,
            X_tr_np=X_np[tr_idx],
            y_tr=y[tr_idx],
            groups_tr=groups[tr_idx],
            domain_col=domain_col,
            domain_order=domain_order,
            device=device,
            low_rec_weight=low_rec_weight,
            inner_n_estimators=inner_n_estimators,
            seed=100 + fold_idx * 10,
        )
        fold_weights_store[f"tr_idx_{fold_idx}"] = tr_idx.astype(np.int32)
        fold_weights_store[f"va_idx_{fold_idx}"] = va_idx.astype(np.int32)
        fold_weights_store[f"w_tr_{fold_idx}"] = w_tr_fold.astype(np.float32)

        tr_keep_rel = w_tr_fold > 0.0
        tr_keep_abs = tr_idx[tr_keep_rel]

        clf, bi = fit_xgb_nested_early_stopping(
            X_tr=X_np[tr_keep_abs],
            y_tr=y[tr_keep_abs],
            w_tr=w_tr_fold[tr_keep_rel],
            groups_tr=groups[tr_keep_abs],
            n_classes=n_classes,
            device=device,
            seed=42 + fold_idx + 1,
            fixed_n_estimators=fixed_n_estimators,
        )
        best_iters.append(bi)

        vp = clf.predict_proba(X_np[va_idx]).astype(np.float32)
        oof_probs[va_idx] = vp

        log_init_f, log_trans_f = estimate_clean_transitions(
            hole_ids[tr_idx], y[tr_idx], w_tr_fold, n_classes=n_classes
        )
        oof_vit[va_idx] = decode_dataset_viterbi(
            hole_ids[va_idx], vp, log_init_f, log_trans_f, trans_weight=trans_w, init_weight=1.0
        )

        acc_all_f = float(np.mean(oof_vit[va_idx] == y[va_idx]))
        n_err_tr = int((~tr_keep_rel).sum())
        fold_stats.append({
            "fold": fold_idx + 1,
            "best_iter": bi,
            "n_tr_quarantined": n_err_tr,
            "va_all_acc": round(acc_all_f, 4),
            "elapsed_s": round(time.time() - tf, 1),
        })
        print(
            f"  Fold {fold_idx+1}/{n_splits} | n_est={bi:3d} | "
            f"tr_quarantined={n_err_tr:4,d} | outer_all_acc={acc_all_f:.4f} | {time.time()-tf:.1f}s"
        )
        del clf
        gc.collect()

    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"fold_nested_weights_{schema}.npz"
    np.savez_compressed(npz_path, **fold_weights_store)
    np.save(out_dir / f"oof_probs_gold0_{schema}.npy", oof_probs)

    qaqc_prod = run_source_qaqc(
        df,
        domain_col=domain_col,
        domain_order=domain_order,
        low_rec_weight=low_rec_weight,
        oof_probs=oof_probs,
        oof_error_min_thickness_m=2.0,
    )
    w_prod = qaqc_prod["qaqc_weight"].to_numpy(dtype=np.float32)
    qaqc_summary = summarize_qaqc(qaqc_prod, domain_col=domain_col)

    qaqc_p1 = run_source_qaqc(df, domain_col=domain_col, domain_order=domain_order, low_rec_weight=low_rec_weight)
    p1_clean_mask = qaqc_p1["qaqc_weight"].to_numpy(dtype=np.float32) > 0.0
    prod_clean_mask = w_prod > 0.0

    vit_all_metrics = evaluate_multiclass(hole_ids, depth_to, y, oof_vit, domain_order, eval_mask=None, lengths=lengths)
    vit_p1_clean_metrics = evaluate_multiclass(hole_ids, depth_to, y, oof_vit, domain_order, eval_mask=p1_clean_mask, lengths=lengths)
    vit_clean_metrics = evaluate_multiclass(hole_ids, depth_to, y, oof_vit, domain_order, eval_mask=prod_clean_mask, lengths=lengths)

    print(f"\n--- {schema.upper()} LEAK-FREE Leave-Projects-Out CV (trans_w={trans_w}) ---")
    print(f"  [PRIMARY] ALL rows (unfiltered)         : Acc={vit_all_metrics['accuracy']:.4f} | Macro-F1={vit_all_metrics['macro_f1']:.4f} | Reversals={vit_all_metrics['total_backward_transitions']}")
    print(f"  [Diag-1]  Pass-1 Clean + Corestones     : Acc={vit_p1_clean_metrics['accuracy']:.4f} | Macro-F1={vit_p1_clean_metrics['macro_f1']:.4f}")
    print(f"  [Diag-2]  Full QA/QC Clean + Corestones : Acc={vit_clean_metrics['accuracy']:.4f} | Macro-F1={vit_clean_metrics['macro_f1']:.4f}")

    qaqc_dir = out_dir / "qaqc"
    qaqc_dir.mkdir(parents=True, exist_ok=True)
    audit_cols = [
        "hole_id", "project_prefix", "depth_from", "depth_to", domain_col,
        "qaqc_tier", "qaqc_reason", "qaqc_suggested",
        "umia", "iol", "fe2o3", "mgo", "sio2", "al2o3", "ni", "co",
    ]
    qaqc_prod[qaqc_prod["qaqc_tier"] == "HUMAN_ERROR"][audit_cols].to_csv(
        qaqc_dir / f"{schema}_human_errors.csv", index=False
    )
    qaqc_prod[qaqc_prod["qaqc_tier"] == "VALID_COMPLEXITY"][audit_cols].to_csv(
        qaqc_dir / f"{schema}_valid_corestones.csv", index=False
    )
    if save_plots:
        _plot_qaqc_diagnostics(qaqc_prod, schema, qaqc_dir / f"{schema}_qaqc_diagnostics.png")

    final_n_est = int(fixed_n_estimators) if fixed_n_estimators is not None else int(np.clip(np.median(best_iters), 120, 420))
    keep_final = w_prod > 0.0
    print(f"\nTraining final Gold-Only {schema} model on {int(keep_final.sum()):,}/{len(df):,} intervals (n_estimators={final_n_est})...")
    final_params = dict(
        n_estimators=final_n_est,
        max_depth=7,
        learning_rate=0.06,
        subsample=0.8,
        colsample_bytree=0.75,
        min_child_weight=20,
        reg_alpha=0.5,
        reg_lambda=2.0,
        objective="multi:softprob",
        num_class=n_classes,
        eval_metric="mlogloss",
        tree_method="hist",
        max_bin=256,
        device=device,
        n_jobs=-1,
        random_state=42,
    )
    final_model = fit_xgb_safe(final_params, X_np[keep_final], y[keep_final], w_prod[keep_final], eval_set=None)
    final_model.get_booster().feature_names = feature_names
    log_init, log_trans = estimate_clean_transitions(hole_ids, y, w_prod, n_classes=n_classes)

    bundle = {
        "schema": schema,
        "qaqc_cleaned": True,
        "gold_plus_silver": False,
        "silver_weight": 0.0,
        "leak_free_v2": True,
        "model": final_model,
        "feature_names": feature_names,
        "assay_columns": ASSAY_COLUMNS,
        "fe_to_fe2o3_factor": FE_TO_FE2O3,
        "domain_order": domain_order,
        "viterbi": {
            "log_init": log_init,
            "log_trans": log_trans,
            "trans_weight": float(trans_w),
            "init_weight": 1.0,
        },
        "training_metadata": {
            "schema": schema,
            "qaqc_cleaned": True,
            "leak_free_v2": True,
            "domain_order": domain_order,
            "n_rows_total": int(len(df)),
            "n_rows_trained": int(keep_final.sum()),
            "n_rows_quarantined_human_error": int((~keep_final).sum()),
            "n_rows_preserved_corestones": qaqc_summary["tiers"]["VALID_COMPLEXITY"]["n_intervals"],
            "n_holes": n_holes,
            "n_projects": n_proj,
            "n_estimators": final_n_est,
            "cv_all_accuracy": vit_all_metrics["accuracy"],
            "cv_all_macro_f1": vit_all_metrics["macro_f1"],
            "cv_clean_accuracy": vit_clean_metrics["accuracy"],
            "cv_clean_macro_f1": vit_clean_metrics["macro_f1"],
        },
    }
    out_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_model_path, compress=3)
    print(f"Saved leak-free Gold-Only {schema} bundle -> {out_model_path} ({time.time()-t0:.1f}s total)")

    return {
        "schema": schema,
        "domain_order": domain_order,
        "trans_weight": float(trans_w),
        "best_iters_per_fold": best_iters,
        "final_n_estimators": final_n_est,
        "fold_stats": fold_stats,
        "qaqc_summary": qaqc_summary,
        "cv_all_rows": vit_all_metrics,
        "cv_p1_clean_rows": vit_p1_clean_metrics,
        "cv_qaqc_clean": vit_clean_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Leak-free QA/QC-cleaned training for Native 3 or Native 5 nickel laterite models.")
    parser.add_argument("--gold-csv", default=str(ROOT_DIR / "data" / "synthetic" / "gold_n3.csv"), help="Input Gold drillhole assay CSV.")
    parser.add_argument("--schema", choices=["native3", "native5"], default="native3", help="Target domain schema.")
    parser.add_argument("--out-model", default=None, help="Output .joblib model bundle path.")
    parser.add_argument("--out-dir", default=str(ROOT_DIR / "outputs" / "synthetic"), help="Directory for CV caches, QA/QC tables, and metrics.")
    parser.add_argument("--fixed-n-est", type=int, default=0, help="Fixed boosting rounds (0 = nested inner early stopping; study uses 300).")
    parser.add_argument("--inner-n-est", type=int, default=220, help="Inner Pass-2 OOF boosting rounds (default 220, matching manuscript).")
    parser.add_argument("--low-rec-weight", type=float, default=0.5, help="Sample weight for Core_Rec<0.70 anomalies <=3m.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_model = Path(args.out_model) if args.out_model else out_dir / "models" / f"{args.schema}_gold_only_model.joblib"
    fixed_n = args.fixed_n_est if args.fixed_n_est > 0 else None

    res = train_native_schema_with_qaqc(
        csv_path=Path(args.gold_csv),
        schema=args.schema,
        out_model_path=out_model,
        out_dir=out_dir,
        device=args.device,
        fixed_n_estimators=fixed_n,
        low_rec_weight=args.low_rec_weight,
        inner_n_estimators=args.inner_n_est,
    )
    metrics_path = out_dir / f"leakfree_gold_only_{args.schema}_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved Gold-Only metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
