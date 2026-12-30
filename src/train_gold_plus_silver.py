"""Leak-Free Fold-Nested Gold+Silver LPO-CV Sweep with 1-SE + Paired Bootstrap Promotion Gate.

Eliminates all cross-validation leakage paths:
  1. Zero Outer-Fold Early-Stopping Leakage: uses matched pre-specified `n_estimators`
     or nested inner project-grouped early stopping inside `tr_idx` ONLY (`va_idx` is never
     passed to `eval_set`).
  2. Fold-Nested Pass-2 OOF QA/QC Filtering + Primary All-Row CV: reuses (or computes)
     strictly fold-nested Pass-2 training weights inside `tr_idx` ONLY, and runs the 1-SE +
     Paired Bootstrap Gate on ALL unfiltered outer-fold Gold rows (`eval_mode='all'`) as primary.
  3. Fold-Nested Silver Label Generation: inside each outer fold `f`, unlabeled portfolio silver
     labels are generated using ONLY fold `f`'s Gold teacher (`sw=0.0`) and transition matrix.
  4. Project-Level Statistics + Drillhole-Clustered 95% CIs: reports project-level median/IQR,
     paired Wilcoxon signed-rank test, and project-clustered bootstrap alongside hole-clustered CIs.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
from silver_generalizer import generate_silver_from_teacher, load_unlabeled_logging_dedup
from source_qaqc import run_source_qaqc
from stat_gate import select_and_gate_silver_weight
from train_native import (
    compute_fold_nested_pass2_weights,
    detect_xgb_device,
    estimate_clean_transitions,
    fit_xgb_nested_early_stopping,
    fit_xgb_safe,
)
from viterbi import decode_dataset_viterbi


def get_or_compute_fold_weights(
    df_gold: pd.DataFrame,
    X_gold_np: np.ndarray,
    y_gold: np.ndarray,
    groups_gold: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    schema: str,
    domain_col: str,
    domain_order: list[str],
    device: str,
    cache_path: Path,
    low_rec_weight: float = 0.5,
    inner_n_estimators: int = 160,
) -> list[np.ndarray]:
    """Load cached fold-nested Pass-2 training weights or compute them strictly inside each `tr_idx`."""
    if cache_path.exists():
        z = np.load(cache_path)
        ok = all(f"w_tr_{i}" in z and len(z[f"w_tr_{i}"]) == len(folds[i][0]) for i in range(len(folds)))
        if ok:
            print(f"  [Cache hit] Loaded fold-nested Pass-2 QA/QC weights -> {cache_path}")
            return [z[f"w_tr_{i}"].astype(np.float32) for i in range(len(folds))]

    print(f"  Computing strictly fold-nested Pass-2 QA/QC weights for {len(folds)} outer folds...")
    store = {}
    weights_list = []
    for f_idx, (tr_idx, va_idx) in enumerate(folds):
        tf = time.time()
        df_tr = df_gold.iloc[tr_idx].reset_index(drop=True)
        w_f, _ = compute_fold_nested_pass2_weights(
            df_tr=df_tr,
            X_tr_np=X_gold_np[tr_idx],
            y_tr=y_gold[tr_idx],
            groups_tr=groups_gold[tr_idx],
            domain_col=domain_col,
            domain_order=domain_order,
            device=device,
            low_rec_weight=low_rec_weight,
            inner_n_estimators=inner_n_estimators,
            seed=100 + f_idx * 10,
        )
        store[f"tr_idx_{f_idx}"] = tr_idx.astype(np.int32)
        store[f"va_idx_{f_idx}"] = va_idx.astype(np.int32)
        store[f"w_tr_{f_idx}"] = w_f.astype(np.float32)
        weights_list.append(w_f)
        print(f"    Fold {f_idx+1}/{len(folds)} nested Pass-2 QA/QC: quarantined={int((w_f<=0).sum()):,} ({time.time()-tf:.1f}s)")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **store)
    return weights_list


def run_leakfree_schema_sweep(
    gold_csv: Path,
    schema: str,
    silver_weights: list[float],
    df_u: pd.DataFrame,
    X_u_np: np.ndarray,
    device: str,
    out_dir: Path,
    model_dir: Path,
    use_cached_oof: bool = False,
    contact_guardrail_m: float = 0.10,
    n_boot: int = 2000,
    fixed_n_estimators: int | None = 300,
    low_rec_weight: float = 0.5,
    inner_n_estimators: int = 220,
) -> dict:
    """Run leak-free fold-nested silver sweep + 1-SE bootstrap gate + final frozen model bundling."""
    t0 = time.time()
    domain_order = DOMAIN_ORDER_3 if schema == "native3" else DOMAIN_ORDER_5
    domain_col = "domain_3" if schema == "native3" else "domain_5"
    n_classes = len(domain_order)
    trans_w = 0.25

    oof_path = out_dir / f"oof_leakfree_{schema}.parquet"
    meta_path = out_dir / f"oof_leakfree_{schema}_meta.json"
    fold_w_cache = out_dir / f"fold_nested_weights_{schema}.npz"

    print(f"\n{'='*84}")
    print(f"LEAK-FREE FOLD-NESTED SILVER LPO-CV SWEEP: {schema.upper()} | weights={silver_weights}")
    print(f"  capacity={'fixed n_est=' + str(fixed_n_estimators) if fixed_n_estimators else 'nested inner GroupKFold'} | low_rec_w={low_rec_weight}")
    print(f"{'='*84}")

    df_gold = load_and_clean_assays(str(gold_csv), require_target=True, schema=schema)
    X_gold, feature_names = build_features(df_gold)
    X_gold_np = X_gold[feature_names].to_numpy(dtype=np.float32)
    y_gold = df_gold["target"].to_numpy(dtype=np.int8)
    hole_gold = df_gold["hole_id"].to_numpy()
    depth_gold = df_gold["depth_to"].to_numpy()
    lengths_gold = np.maximum((df_gold["depth_to"] - df_gold["depth_from"]).to_numpy(dtype=np.float64), 0.0)
    groups_gold = df_gold["project_prefix"].to_numpy()

    n_splits = min(5, int(df_gold["project_prefix"].nunique()))
    gkf = GroupKFold(n_splits=n_splits)
    folds = list(gkf.split(X_gold_np, y_gold, groups=groups_gold))

    q_p1 = run_source_qaqc(df_gold, domain_col=domain_col, domain_order=domain_order, low_rec_weight=low_rec_weight)
    p1_clean_mask = q_p1["qaqc_weight"].to_numpy(dtype=np.float32) > 0.0

    fold_silver_summaries: list[dict] = []

    if use_cached_oof and oof_path.exists() and meta_path.exists():
        print(f"  [Cache hit] Loading leak-free OOF predictions -> {oof_path}")
        oof_df = pd.read_parquet(oof_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            meta_saved = json.load(f)
        n_est_by_sw = {float(k): int(v) for k, v in meta_saved["n_est_by_sw"].items()}
        oof_probs_gold0 = np.load(out_dir / f"oof_probs_gold0_{schema}.npy")
        fold_silver_summaries = meta_saved.get("fold_silver_summaries", [])
        missing_sw = [sw for sw in silver_weights if f"pred_sw{float(sw)}" not in oof_df.columns]
        if missing_sw:
            raise ValueError(f"Cached {oof_path} missing silver_weights={missing_sw}; re-run without --use-cached-oof.")
    else:
        fold_w_list = get_or_compute_fold_weights(
            df_gold, X_gold_np, y_gold, groups_gold, folds,
            schema=schema, domain_col=domain_col, domain_order=domain_order,
            device=device, cache_path=fold_w_cache, low_rec_weight=low_rec_weight,
            inner_n_estimators=min(inner_n_estimators, fixed_n_estimators or inner_n_estimators),
        )

        oof_preds = {float(sw): np.empty(len(df_gold), dtype=np.int8) for sw in silver_weights}
        oof_probs_gold0 = np.zeros((len(df_gold), n_classes), dtype=np.float32)
        iters_by_sw: dict[float, list[int]] = {float(sw): [] for sw in silver_weights}

        for fold_idx, (tr_idx, va_idx) in enumerate(folds):
            tf = time.time()
            w_tr_fold = fold_w_list[fold_idx]
            tr_keep_rel = w_tr_fold > 0.0
            tr_keep_abs = tr_idx[tr_keep_rel]
            li_f, lt_f = estimate_clean_transitions(hole_gold[tr_idx], y_gold[tr_idx], w_tr_fold, n_classes=n_classes)

            teacher_f, bi0 = fit_xgb_nested_early_stopping(
                X_tr=X_gold_np[tr_keep_abs],
                y_tr=y_gold[tr_keep_abs],
                w_tr=w_tr_fold[tr_keep_rel],
                groups_tr=groups_gold[tr_keep_abs],
                n_classes=n_classes,
                device=device,
                seed=42 + fold_idx + 1,
                fixed_n_estimators=fixed_n_estimators,
            )
            iters_by_sw[0.0].append(bi0)

            vp0 = teacher_f.predict_proba(X_gold_np[va_idx]).astype(np.float32)
            oof_probs_gold0[va_idx] = vp0
            oof_preds[0.0][va_idx] = decode_dataset_viterbi(
                hole_gold[va_idx], vp0, li_f, lt_f, trans_weight=trans_w, init_weight=1.0
            )
            acc0 = float(np.mean(oof_preds[0.0][va_idx] == y_gold[va_idx]))

            p_u_fold = teacher_f.predict_proba(X_u_np).astype(np.float32)
            del teacher_f
            gc.collect()

            y_sil_f, w_sil_f, _, sil_sum_f = generate_silver_from_teacher(
                df_u_dedup=df_u,
                teacher_probs=p_u_fold,
                log_init=li_f,
                log_trans=lt_f,
                schema=schema,
                max_cst_enclosed_m=3.0,
                low_rec_weight=low_rec_weight,
            )
            del p_u_fold
            gc.collect()
            sil_keep_f = w_sil_f > 0.0
            fold_silver_summaries.append({
                "fold": fold_idx + 1,
                "usable_silver_rows": int(sil_keep_f.sum()),
                "quarantined_silver_rows": int((~sil_keep_f).sum()),
                "tier_counts": sil_sum_f["tier_counts"],
            })
            print(
                f"  Fold {fold_idx+1}/{n_splits} | sw=0.0 (n_est={bi0}, acc_all={acc0:.4f}) | "
                f"fold-silver usable={int(sil_keep_f.sum()):,}/{len(df_u):,}"
            )

            X_sil_f = X_u_np[sil_keep_f]
            y_sil_k = y_sil_f[sil_keep_f]
            w_sil_k = w_sil_f[sil_keep_f]

            for sw in silver_weights:
                if sw == 0.0:
                    continue
                clf_sw, bi_sw = fit_xgb_nested_early_stopping(
                    X_tr=X_gold_np[tr_keep_abs],
                    y_tr=y_gold[tr_keep_abs],
                    w_tr=w_tr_fold[tr_keep_rel],
                    groups_tr=groups_gold[tr_keep_abs],
                    n_classes=n_classes,
                    device=device,
                    seed=42 + fold_idx + 1,
                    fixed_n_estimators=fixed_n_estimators,
                    X_extra=X_sil_f,
                    y_extra=y_sil_k,
                    w_extra=w_sil_k * np.float32(sw),
                )
                iters_by_sw[float(sw)].append(bi_sw)
                vp_sw = clf_sw.predict_proba(X_gold_np[va_idx]).astype(np.float32)
                oof_preds[float(sw)][va_idx] = decode_dataset_viterbi(
                    hole_gold[va_idx], vp_sw, li_f, lt_f, trans_weight=trans_w, init_weight=1.0
                )
                acc_sw = float(np.mean(oof_preds[float(sw)][va_idx] == y_gold[va_idx]))
                print(f"    Fold {fold_idx+1}/{n_splits} | sw={sw:.1f} | acc_all={acc_sw:.4f} (d={acc_sw-acc0:+.4f})")
                del clf_sw, vp_sw
                gc.collect()

            del X_sil_f, y_sil_k, w_sil_k, y_sil_f, w_sil_f
            gc.collect()
            print(f"  -- Completed Fold {fold_idx+1}/{n_splits} in {time.time()-tf:.1f}s --")

        q_prod_diag = run_source_qaqc(
            df_gold, domain_col=domain_col, domain_order=domain_order,
            low_rec_weight=low_rec_weight, oof_probs=oof_probs_gold0, oof_error_min_thickness_m=2.0,
        )
        prod_clean_mask = q_prod_diag["qaqc_weight"].to_numpy(dtype=np.float32) > 0.0

        oof_df = pd.DataFrame({
            "hole_id": hole_gold,
            "project_prefix": groups_gold,
            "depth_to": depth_gold.astype(np.float32),
            "y_true": y_gold,
            "p1_clean_mask": p1_clean_mask,
            "clean_mask": prod_clean_mask,
        })
        n_est_by_sw = {}
        for sw in silver_weights:
            oof_df[f"pred_sw{float(sw)}"] = oof_preds[float(sw)]
            n_est_by_sw[float(sw)] = (
                int(fixed_n_estimators) if fixed_n_estimators is not None
                else int(np.clip(np.median(iters_by_sw[float(sw)]), 120, 420))
            )

        out_dir.mkdir(parents=True, exist_ok=True)
        oof_df.to_parquet(oof_path, index=False)
        np.save(out_dir / f"oof_probs_gold0_{schema}.npy", oof_probs_gold0)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({
                "n_est_by_sw": {str(k): v for k, v in n_est_by_sw.items()},
                "fold_silver_summaries": fold_silver_summaries,
            }, f, indent=2)

    print(f"\n[Gate - PRIMARY ALL-ROW CV] 1-SE + Paired Bootstrap + Project-Level Stats (n_boot={n_boot})...")
    gate_all = select_and_gate_silver_weight(
        oof_df=oof_df,
        silver_weights=silver_weights,
        domain_order=domain_order,
        contact_mae_guardrail_m=contact_guardrail_m,
        detection_drop_guardrail=-0.02,
        n_boot=n_boot,
        seed=42,
        eval_mode="all",
    )
    gate_clean = select_and_gate_silver_weight(
        oof_df=oof_df,
        silver_weights=silver_weights,
        domain_order=domain_order,
        contact_mae_guardrail_m=contact_guardrail_m,
        detection_drop_guardrail=-0.02,
        n_boot=n_boot,
        seed=42,
        eval_mode="clean",
    )
    print(f"  [PRIMARY ALL-ROW] DECISION: {gate_all['gate_reason']}")

    q_prod = run_source_qaqc(
        df_gold, domain_col=domain_col, domain_order=domain_order,
        low_rec_weight=low_rec_weight, oof_probs=oof_probs_gold0, oof_error_min_thickness_m=2.0,
    )
    w_gold_prod = q_prod["qaqc_weight"].to_numpy(dtype=np.float32)
    g_keep = w_gold_prod > 0.0
    global_log_init, global_log_trans = estimate_clean_transitions(hole_gold, y_gold, w_gold_prod, n_classes=n_classes)

    model_dir.mkdir(parents=True, exist_ok=True)
    gold_path = model_dir / f"{schema}_gold_only_model.joblib"
    prod_path = model_dir / f"{schema}_model.joblib"

    def _fit_prod_model(
        sw_fit: float,
        X_sil_p: np.ndarray | None = None,
        y_sil_p: np.ndarray | None = None,
        w_sil_p: np.ndarray | None = None,
    ) -> dict:
        n_est = n_est_by_sw[float(sw_fit)]
        if sw_fit > 0.0 and X_sil_p is not None:
            X_full = np.vstack([X_gold_np[g_keep], X_sil_p])
            y_full = np.concatenate([y_gold[g_keep], y_sil_p])
            w_full = np.concatenate([w_gold_prod[g_keep], w_sil_p * np.float32(sw_fit)])
            n_sil_tr = int(len(y_sil_p))
        else:
            X_full = X_gold_np[g_keep]
            y_full = y_gold[g_keep]
            w_full = w_gold_prod[g_keep]
            n_sil_tr = 0

        full_params = dict(
            n_estimators=n_est,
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
        mdl = fit_xgb_safe(full_params, X_full, y_full, w_full, eval_set=None)
        mdl.get_booster().feature_names = feature_names
        if sw_fit > 0.0:
            del X_full, y_full, w_full
            gc.collect()

        sw_stat_all = gate_all["per_sw_bootstrap"][str(float(sw_fit))]
        sw_stat_clean = gate_clean["per_sw_bootstrap"][str(float(sw_fit))]
        return {
            "schema": schema,
            "qaqc_cleaned": True,
            "leak_free_v2": True,
            "gold_plus_silver": bool(sw_fit > 0.0),
            "silver_weight": float(sw_fit),
            "selection_method": "Leak-Free Fold-Nested 1-SE + Paired Bootstrap Gate (All-Row Gold LPO-CV)",
            "model": mdl,
            "feature_names": feature_names,
            "assay_columns": ASSAY_COLUMNS,
            "fe_to_fe2o3_factor": FE_TO_FE2O3,
            "domain_order": domain_order,
            "viterbi": {
                "log_init": global_log_init,
                "log_trans": global_log_trans,
                "trans_weight": float(trans_w),
                "init_weight": 1.0,
            },
            "training_metadata": {
                "schema": schema,
                "qaqc_cleaned": True,
                "leak_free_v2": True,
                "gold_plus_silver": bool(sw_fit > 0.0),
                "silver_weight": float(sw_fit),
                "low_rec_weight": float(low_rec_weight),
                "n_gold_rows_total": int(len(df_gold)),
                "n_gold_rows_trained": int(g_keep.sum()),
                "n_silver_rows_trained": n_sil_tr,
                "n_estimators": n_est,
                "cv_all_accuracy": round(sw_stat_all["accuracy"], 4),
                "cv_all_macro_f1": round(sw_stat_all["macro_f1"], 4),
                "cv_all_macro_f1_se": round(sw_stat_all["macro_f1_se"], 5),
                "cv_all_macro_f1_ci95": [round(x, 4) for x in sw_stat_all["macro_f1_ci95"]],
                "cv_clean_accuracy": round(sw_stat_clean["accuracy"], 4),
                "cv_clean_macro_f1": round(sw_stat_clean["macro_f1"], 4),
                "gate_decision": gate_all["gate_reason"],
            },
        }

    print(f"  Fitting Gold-Only (sw=0.0) bundle -> {gold_path}")
    b_gold = _fit_prod_model(0.0)
    joblib.dump(b_gold, gold_path, compress=3)

    p_u_prod = b_gold["model"].predict_proba(X_u_np).astype(np.float32)
    y_sil_prod, w_sil_prod, _, prod_sil_summary = generate_silver_from_teacher(
        df_u_dedup=df_u,
        teacher_probs=p_u_prod,
        log_init=global_log_init,
        log_trans=global_log_trans,
        schema=schema,
        max_cst_enclosed_m=3.0,
        low_rec_weight=low_rec_weight,
    )
    del p_u_prod
    gc.collect()
    sil_keep_prod = w_sil_prod > 0.0
    print(f"  Production silver (low_rec_w={low_rec_weight}): usable={int(sil_keep_prod.sum()):,}/{len(df_u):,} | tiers={prod_sil_summary['tier_counts']}")

    promoted_sw = gate_all["promoted_sw"]
    if gate_all["passed_gate"] and promoted_sw > 0.0:
        print(f"  Fitting promoted Gold+Silver model (sw={promoted_sw}) -> {prod_path}")
        win_bundle = _fit_prod_model(
            promoted_sw,
            X_sil_p=X_u_np[sil_keep_prod],
            y_sil_p=y_sil_prod[sil_keep_prod],
            w_sil_p=w_sil_prod[sil_keep_prod],
        )
        joblib.dump(win_bundle, prod_path, compress=3)
        del win_bundle
    else:
        shutil.copy2(gold_path, prod_path)
        print(f"  Retained Gold-Only model as production bundle -> {prod_path}")

    # Also save a sw=0.2 Gold+Silver candidate bundle if requested/evaluated for diagnostic cross-schema checks
    diag_sw = 0.2 if 0.2 in [float(w) for w in silver_weights] else None
    if diag_sw is not None:
        cand_path = model_dir / f"{schema}_silver_sw{diag_sw}_model.joblib"
        if promoted_sw == diag_sw and gate_all["passed_gate"]:
            shutil.copy2(prod_path, cand_path)
        else:
            cand_bundle = _fit_prod_model(
                diag_sw,
                X_sil_p=X_u_np[sil_keep_prod],
                y_sil_p=y_sil_prod[sil_keep_prod],
                w_sil_p=w_sil_prod[sil_keep_prod],
            )
            joblib.dump(cand_bundle, cand_path, compress=3)
            del cand_bundle

    del b_gold
    gc.collect()

    eval_all_0 = evaluate_multiclass(hole_gold, depth_gold, y_gold, oof_df["pred_sw0.0"].to_numpy(), domain_order, lengths=lengths_gold)
    eval_all_p = evaluate_multiclass(hole_gold, depth_gold, y_gold, oof_df[f"pred_sw{float(promoted_sw)}"].to_numpy(), domain_order, lengths=lengths_gold)

    return {
        "schema": schema,
        "domain_order": domain_order,
        "silver_weights": silver_weights,
        "fixed_n_estimators": fixed_n_estimators,
        "low_rec_weight": low_rec_weight,
        "n_est_by_sw": {str(k): v for k, v in n_est_by_sw.items()},
        "oof_parquet": str(oof_path),
        "gold_model_path": str(gold_path),
        "prod_model_path": str(prod_path),
        "fold_silver_summaries": fold_silver_summaries,
        "production_silver_summary": prod_sil_summary,
        "gate_all_rows": gate_all,
        "gate_clean_rows": gate_clean,
        "cv_all_sw0": eval_all_0,
        "cv_all_promoted": eval_all_p,
        "elapsed_s": round(time.time() - t0, 1),
    }


def plot_1se_gate_summary(res3: dict, res5: dict, out_png: Path) -> None:
    """Plot All-Row Gold LPO-CV Macro-F1 with 1-SE band and Paired Contact delta-MAE 95% CIs."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2))

    for col_idx, (res, title_prefix) in enumerate([
        (res3, "Native 3-Domain (LIM / SAP / BRK)"),
        (res5, "Native 5-Domain (OVB / LIM / SAP / BSAP / BRK)"),
    ]):
        g = res["gate_all_rows"]
        ws = sorted(float(w) for w in res["silver_weights"])
        f1s = [g["per_sw_bootstrap"][str(w)]["macro_f1"] * 100 for w in ws]
        ses = [g["per_sw_bootstrap"][str(w)]["macro_f1_se"] * 100 for w in ws]
        thr = g["one_se_threshold"] * 100

        ax_top = axes[0, col_idx]
        ax_top.errorbar(ws, f1s, yerr=ses, marker="o", lw=2.2, capsize=5, color="#2b6cb0", label="All-Row LPO-CV Macro-F1 (+/- 1 SE)")
        ax_top.axhline(thr, color="#805ad5", linestyle="--", lw=1.5, label=f"1-SE Threshold ({thr:.2f}%)")
        ax_top.axhspan(thr, g["max_macro_f1"] * 100, color="#805ad5", alpha=0.09)
        ax_top.axvline(
            g["one_se_selected_sw"],
            color="#2f855a" if g["passed_gate"] else "#c53030",
            linestyle=":",
            lw=1.8,
            label=f"1-SE Pick: sw={g['one_se_selected_sw']} ({'PROMOTED' if g['passed_gate'] else 'KEPT GOLD'})",
        )
        ax_top.set_xlabel("Silver Sample Weight (0.0 = Gold-Only)")
        ax_top.set_ylabel("All-Row Gold LPO-CV Macro-F1 (%)")
        ax_top.set_title(f"{title_prefix}\nLeak-Free 1-SE Selection (n={g['n_holes']:,} holes, B={g['n_boot']})")
        ax_top.legend(fontsize=8.3, loc="lower right")

        ax_bot = axes[1, col_idx]
        target_sw = g["one_se_selected_sw"] if g["one_se_selected_sw"] > 0.0 else g["sw_max"]
        if target_sw == 0.0:
            target_sw = [w for w in ws if w > 0.0][0]
        cboots = g["paired_vs_gold"][str(target_sw)]["contact_boots"]
        cnames = list(cboots.keys())
        y_pos = np.arange(len(cnames))
        d_means = [cboots[c]["delta_mae_m"] for c in cnames]
        err_lo = [cboots[c]["delta_mae_m"] - cboots[c]["delta_mae_ci95"][0] for c in cnames]
        err_hi = [cboots[c]["delta_mae_ci95"][1] - cboots[c]["delta_mae_m"] for c in cnames]
        colors_c = ["#2f855a" if (np.isnan(cboots[c]["delta_mae_ci95"][1]) or cboots[c]["delta_mae_ci95"][1] <= g["contact_mae_guardrail_m"]) else "#e53e3e" for c in cnames]

        for yp, dm, lo, hi, col in zip(y_pos, d_means, err_lo, err_hi, colors_c):
            if np.isfinite(dm):
                ax_bot.errorbar([dm], [yp], xerr=[[lo], [hi]], fmt="o", color=col, capsize=5, lw=2.0, markersize=7)
        ax_bot.axvline(0.0, color="#4a5568", linestyle="-", lw=1.0)
        ax_bot.axvline(
            g["contact_mae_guardrail_m"], color="#c53030", linestyle="--", lw=1.6,
            label=f"Physical Guardrail (upper 95% CI <= +{g['contact_mae_guardrail_m']:.2f} m)",
        )
        ax_bot.set_yticks(y_pos)
        ax_bot.set_yticklabels([c.replace("_contact", "").replace("_", " / ") for c in cnames], fontsize=9.5)
        ax_bot.set_xlabel("Paired Delta Contact MAE (Silver - Gold, m; negative = better)")
        ax_bot.set_title(f"Paired Contact Guardrail Check: sw={target_sw} vs. Gold-Only (sw=0.0)")
        ax_bot.legend(fontsize=8.3, loc="lower right")

    fig.suptitle("Leak-Free Fold-Nested Model Selection: 1-SE Rule + Paired Bootstrap Gate", fontsize=13, y=0.99)
    fig.tight_layout()
    fig.savefig(out_png, dpi=155, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Leak-free fold-nested silver sweep with 1-SE + paired bootstrap gate.")
    parser.add_argument("--gold-n3-csv", default=str(ROOT_DIR / "data" / "synthetic" / "gold_n3.csv"))
    parser.add_argument("--gold-n5-csv", default=str(ROOT_DIR / "data" / "synthetic" / "gold_n5.csv"))
    parser.add_argument("--unlabeled-csv", default=str(ROOT_DIR / "data" / "synthetic" / "portfolio_u.csv"))
    parser.add_argument("--out-dir", default=str(ROOT_DIR / "outputs" / "synthetic"))
    parser.add_argument("--model-dir", default=None, help="Directory to save trained bundles (default: <out-dir>/models).")
    parser.add_argument("--use-cached-oof", action="store_true", help="Reload saved leak-free OOF parquets.")
    parser.add_argument("--contact-guardrail", type=float, default=0.10, help="Upper 95%% CI ceiling for delta contact MAE (m).")
    parser.add_argument("--n-boot", type=int, default=2000, help="Bootstrap resamples.")
    parser.add_argument("--fixed-n-est", type=int, default=300, help="Fixed boosting rounds (0 = nested inner ES; study uses 300).")
    parser.add_argument("--inner-n-est", type=int, default=220, help="Inner Pass-2 OOF boosting rounds (default 220, matching manuscript).")
    parser.add_argument("--low-rec-weight", type=float, default=0.5, help="Sample weight for Core_Rec<0.70 <=3m anomalies.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--schemas", nargs="+", choices=["native3", "native5"], default=["native3", "native5"])
    args = parser.parse_args()

    t_all = time.time()
    out_dir = Path(args.out_dir)
    model_dir = Path(args.model_dir) if args.model_dir else out_dir / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    fixed_n = args.fixed_n_est if args.fixed_n_est > 0 else None

    device = detect_xgb_device() if args.device == "auto" else args.device
    print(f"XGBoost device: {device.upper()} | fixed_n_est={fixed_n} | low_rec_w={args.low_rec_weight} | n_boot={args.n_boot}")

    print("1. Loading deduplicated unlabeled portfolio & building 104 assay-only features...")
    df_u = load_unlabeled_logging_dedup(args.unlabeled_csv)
    X_u, u_feat_names = build_features(df_u)
    X_u_np = X_u[u_feat_names].to_numpy(dtype=np.float32)
    del X_u
    gc.collect()
    print(f"   Loaded unlabeled portfolio: {len(df_u):,} intervals across {df_u['hole_id'].nunique():,} holes.")

    results = {}
    if "native3" in args.schemas:
        results["native3"] = run_leakfree_schema_sweep(
            gold_csv=Path(args.gold_n3_csv),
            schema="native3",
            silver_weights=[0.0, 0.1, 0.2, 0.4, 0.6],
            df_u=df_u,
            X_u_np=X_u_np,
            device=device,
            out_dir=out_dir,
            model_dir=model_dir,
            use_cached_oof=args.use_cached_oof,
            contact_guardrail_m=args.contact_guardrail,
            n_boot=args.n_boot,
            fixed_n_estimators=fixed_n,
            low_rec_weight=args.low_rec_weight,
            inner_n_estimators=args.inner_n_est,
        )

    if "native5" in args.schemas:
        results["native5"] = run_leakfree_schema_sweep(
            gold_csv=Path(args.gold_n5_csv),
            schema="native5",
            silver_weights=[0.0, 0.2, 0.4, 0.6],
            df_u=df_u,
            X_u_np=X_u_np,
            device=device,
            out_dir=out_dir,
            model_dir=model_dir,
            use_cached_oof=args.use_cached_oof,
            contact_guardrail_m=args.contact_guardrail,
            n_boot=args.n_boot,
            fixed_n_estimators=fixed_n,
            low_rec_weight=args.low_rec_weight,
            inner_n_estimators=args.inner_n_est,
        )

    json_path = out_dir / "silver_gate_report.json"
    payload = {
        **results,
        "contact_guardrail_m": args.contact_guardrail,
        "n_boot": args.n_boot,
        "fixed_n_estimators": fixed_n,
        "low_rec_weight": args.low_rec_weight,
        "total_runtime_s": round(time.time() - t_all, 1),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    if "native3" in payload and "native5" in payload:
        plot_1se_gate_summary(payload["native3"], payload["native5"], out_dir / "silver_1se_gate_summary.png")
    print(f"\nSaved leak-free silver gate report -> {json_path} ({time.time() - t_all:.1f}s total)")


if __name__ == "__main__":
    main()
