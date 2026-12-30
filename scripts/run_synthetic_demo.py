"""End-to-End Verification Runner on the Synthetic Nickel Laterite Benchmark.

Executes the full manuscript workflow in ~1-2 minutes:
  1. Generates `data/synthetic/*.csv` (if not already present).
  2. Runs Two-Pass Geochemical QA/QC (`source_qaqc.py`) and prints `CLEAN` / `VALID_COMPLEXITY` / `HUMAN_ERROR` counts.
  3. Trains leak-free Native 3 and Native 5 Gold-Only models (`train_native.py`).
  4. Runs core ablations & simple baselines (`run_ablations.py`) verifying Naive Removal vs Two-Pass
     corestone recall and XGBoost+Viterbi vs pointwise/smoothed rule baselines with 0 reversals.
  5. Runs leak-free fold-nested silver labeling + 1-SE bootstrap gate (`train_gold_plus_silver.py`)
     on `portfolio_u.csv`.
  6. Runs production inference (`predict.py`) and external blind evaluation (`blind_eval.py`)
     on `blind_a.csv` and `blind_b.csv`, exporting predictions, contacts, unsolved queues,
     meterage-weighted confusion matrices, and contained-Ni reconciliation tables.

Usage:
    python scripts/run_synthetic_demo.py --out-dir outputs/synthetic_demo
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPTS_DIR.parent
SRC_DIR = ROOT_DIR / "src"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from blind_eval import evaluate_blind_deposit, format_markdown_report
from features import build_features
from generate_synthetic_benchmark import generate_all
from predict import predict_file
from preprocessing import DOMAIN_ORDER_3, DOMAIN_ORDER_5, load_and_clean_assays
from run_ablations import (
    run_exp1_qaqc_and_baselines,
    run_exp2_eoh_ablation,
    run_exp3_qaqc_sensitivity,
)
from silver_generalizer import load_unlabeled_logging_dedup
from source_qaqc import run_source_qaqc, summarize_qaqc
from train_gold_plus_silver import get_or_compute_fold_weights, plot_1se_gate_summary, run_leakfree_schema_sweep
from train_native import detect_xgb_device, train_native_schema_with_qaqc

from sklearn.model_selection import GroupKFold


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full end-to-end synthetic nickel laterite domaining demo.")
    parser.add_argument("--data-dir", default=str(ROOT_DIR / "data" / "synthetic"))
    parser.add_argument("--out-dir", default=str(ROOT_DIR / "outputs" / "synthetic_demo"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-est", type=int, default=100, help="XGBoost trees for fast demo (default 100; paper uses 300).")
    parser.add_argument("--n-boot", type=int, default=500, help="Bootstrap draws for fast demo (default 500; paper uses 2000-10000).")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    t0 = time.time()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    model_dir = out_dir / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    device = detect_xgb_device() if args.device == "auto" else args.device
    print("=" * 84)
    print(f"SYNTHETIC NICKEL LATERITE DOMAINING PIPELINE DEMO (device={device.upper()})")
    print("=" * 84)

    # ------------------------------------------------------------------
    # STEP 1: Generate Synthetic Benchmark CSVs (if not present)
    # ------------------------------------------------------------------
    print("\n[STEP 1/6] Generating synthetic benchmark CSVs...")
    expected_csvs = [data_dir / f for f in ("gold_n3.csv", "gold_n5.csv", "portfolio_u.csv", "blind_a.csv", "blind_b.csv")]
    if not all(p.exists() for p in expected_csvs):
        generate_all(data_dir, seed=args.seed)
    else:
        print(f"  Using existing synthetic CSVs in {data_dir}")

    gold_n3_csv = data_dir / "gold_n3.csv"
    gold_n5_csv = data_dir / "gold_n5.csv"
    portfolio_u_csv = data_dir / "portfolio_u.csv"
    blind_a_csv = data_dir / "blind_a.csv"
    blind_b_csv = data_dir / "blind_b.csv"

    # ------------------------------------------------------------------
    # STEP 2: Pass-1 Geochemical QA/QC Audit
    # ------------------------------------------------------------------
    print("\n[STEP 2/6] Running Pass-1 Geochemical QA/QC audit...")
    qaqc_overview = {}
    for schema, csv_p, dord, dcol in [
        ("native3", gold_n3_csv, DOMAIN_ORDER_3, "domain_3"),
        ("native5", gold_n5_csv, DOMAIN_ORDER_5, "domain_5"),
    ]:
        df_s = load_and_clean_assays(str(csv_p), require_target=True, schema=schema)
        q_s = run_source_qaqc(df_s, domain_col=dcol, domain_order=dord, low_rec_weight=0.5)
        summ = summarize_qaqc(q_s, domain_col=dcol)
        qaqc_overview[schema] = summ
        t_c = summ["tiers"]
        print(
            f"  {schema.upper()}: CLEAN={t_c['CLEAN']['n_intervals']:,} | "
            f"VALID_COMPLEXITY={t_c['VALID_COMPLEXITY']['n_intervals']:,} | "
            f"BOUNDARY_REVIEW={t_c['BOUNDARY_REVIEW']['n_intervals']:,} | "
            f"HUMAN_ERROR={t_c['HUMAN_ERROR']['n_intervals']:,}"
        )

    # ------------------------------------------------------------------
    # STEP 3: Train Leak-Free Native 3 and Native 5 Gold-Only Models
    # ------------------------------------------------------------------
    print("\n[STEP 3/6] Training leak-free Gold-Only Native 3 & Native 5 models...")
    gold3_model_p = model_dir / "native3_gold_only_model.joblib"
    gold5_model_p = model_dir / "native5_gold_only_model.joblib"
    res_n3 = train_native_schema_with_qaqc(
        csv_path=gold_n3_csv, schema="native3", out_model_path=gold3_model_p, out_dir=out_dir,
        device=device, fixed_n_estimators=args.n_est, inner_n_estimators=min(80, args.n_est),
    )
    res_n5 = train_native_schema_with_qaqc(
        csv_path=gold_n5_csv, schema="native5", out_model_path=gold5_model_p, out_dir=out_dir,
        device=device, fixed_n_estimators=args.n_est, inner_n_estimators=min(80, args.n_est),
    )
    assert res_n3["cv_all_rows"]["total_backward_transitions"] == 0, "Native 3 CV had reversals!"
    assert res_n5["cv_all_rows"]["total_backward_transitions"] == 0, "Native 5 CV had reversals!"

    # ------------------------------------------------------------------
    # STEP 4: Core Ablations & Simple Baselines (Exp 1, Exp 2, Exp 3)
    # ------------------------------------------------------------------
    print("\n[STEP 4/6] Running consolidated ablations & simple baselines (seeds=[42, 101])...")
    df_u = load_unlabeled_logging_dedup(str(portfolio_u_csv))
    X_u, u_fnames = build_features(df_u)
    X_u_np = X_u[u_fnames].to_numpy(dtype=np.float32)

    ablations: dict = {"exp1_qaqc_and_baselines": {}, "exp2_eoh_ablation": {}}
    for schema, csv_p, dord, dcol in [
        ("native3", gold_n3_csv, DOMAIN_ORDER_3, "domain_3"),
        ("native5", gold_n5_csv, DOMAIN_ORDER_5, "domain_5"),
    ]:
        df_g = load_and_clean_assays(str(csv_p), require_target=True, schema=schema)
        X_g, fnames = build_features(df_g)
        X_g_np = X_g[fnames].to_numpy(dtype=np.float32)
        y_g = df_g["target"].to_numpy(dtype=np.int8)
        groups_g = df_g["project_prefix"].to_numpy()
        folds = list(GroupKFold(n_splits=min(5, int(df_g["project_prefix"].nunique()))).split(X_g_np, y_g, groups=groups_g))
        w_twopass = get_or_compute_fold_weights(
            df_g, X_g_np, y_g, groups_g, folds,
            schema=schema, domain_col=dcol, domain_order=dord,
            device=device, cache_path=out_dir / f"fold_nested_weights_{schema}.npz",
        )
        ablations["exp1_qaqc_and_baselines"][schema] = run_exp1_qaqc_and_baselines(
            schema, df_g, X_g_np, folds, w_twopass,
            device=device, seeds=[42, 101], n_estimators=args.n_est, n_boot=args.n_boot,
        )
        ablations["exp2_eoh_ablation"][schema] = run_exp2_eoh_ablation(
            schema, df_g, X_g, fnames, folds, w_twopass,
            device=device, n_estimators=args.n_est, n_boot=args.n_boot,
        )
        if schema == "native3":
            ablations["exp3_qaqc_sensitivity"] = run_exp3_qaqc_sensitivity(
                df_g, X_g_np, folds, w_twopass, df_u, X_u_np, device=device, n_estimators=args.n_est,
            )

    (out_dir / "ablations_report.json").write_text(json.dumps(ablations, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # STEP 5: Fold-Nested Silver Labeling + 1-SE Bootstrap Gate
    # ------------------------------------------------------------------
    print("\n[STEP 5/6] Running leak-free fold-nested silver sweep + 1-SE bootstrap gate...")
    sil3 = run_leakfree_schema_sweep(
        gold_csv=gold_n3_csv, schema="native3", silver_weights=[0.0, 0.2, 0.4],
        df_u=df_u, X_u_np=X_u_np, device=device, out_dir=out_dir, model_dir=model_dir,
        n_boot=args.n_boot, fixed_n_estimators=args.n_est,
    )
    sil5 = run_leakfree_schema_sweep(
        gold_csv=gold_n5_csv, schema="native5", silver_weights=[0.0, 0.2, 0.4],
        df_u=df_u, X_u_np=X_u_np, device=device, out_dir=out_dir, model_dir=model_dir,
        n_boot=args.n_boot, fixed_n_estimators=args.n_est,
    )
    (out_dir / "silver_gate_report.json").write_text(json.dumps({"native3": sil3, "native5": sil5}, indent=2), encoding="utf-8")
    plot_1se_gate_summary(sil3, sil5, out_dir / "silver_1se_gate_summary.png")

    # ------------------------------------------------------------------
    # STEP 6: Production Inference (`predict.py`) + External Blind Eval (`blind_eval.py`)
    # ------------------------------------------------------------------
    print("\n[STEP 6/6] Running production inference and external blind evaluations...")
    prod3_model_p = model_dir / "native3_model.joblib"
    prod5_model_p = model_dir / "native5_model.joblib"
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    predict_file(str(blind_a_csv), str(pred_dir / "blind_a_pred_n3.csv"), schema="native3", model_path=str(prod3_model_p))
    predict_file(str(blind_b_csv), str(pred_dir / "blind_b_pred_n5.csv"), schema="native5", model_path=str(prod5_model_p))

    rep_a = evaluate_blind_deposit(
        blind_a_csv, gold3_path=gold3_model_p, prod3_path=prod3_model_p,
        gold5_path=gold5_model_p, prod5_path=prod5_model_p, n_boot=args.n_boot,
    )
    rep_b = evaluate_blind_deposit(
        blind_b_csv, gold3_path=gold3_model_p, prod3_path=prod3_model_p,
        gold5_path=gold5_model_p, prod5_path=prod5_model_p, n_boot=args.n_boot,
    )
    assert rep_a["reversals_prod_n3"] == 0 and rep_a["reversals_prod_n5"] == 0, "Blind A had reversals!"
    assert rep_b["reversals_prod_n3"] == 0 and rep_b["reversals_prod_n5"] == 0, "Blind B had reversals!"

    blind_md = format_markdown_report([rep_a, rep_b], n_boot=args.n_boot)
    (out_dir / "blind_eval_report.json").write_text(json.dumps([rep_a, rep_b], indent=2), encoding="utf-8")
    (out_dir / "blind_eval_report.md").write_text(blind_md, encoding="utf-8")

    # Write compact top-level demo verification summary
    summary = {
        "status": "SUCCESS",
        "elapsed_s": round(time.time() - t0, 1),
        "qaqc_pass1_tiers": {k: {t: v["n_intervals"] for t, v in val["tiers"].items()} for k, val in qaqc_overview.items()},
        "gold_cv_macro_f1": {
            "native3": round(res_n3["cv_all_rows"]["macro_f1"], 4),
            "native5": round(res_n5["cv_all_rows"]["macro_f1"], 4),
        },
        "zero_reversals_verified": True,
        "silver_gate_decisions": {
            "native3_promoted_sw": sil3["gate_all_rows"]["promoted_sw"],
            "native5_promoted_sw": sil5["gate_all_rows"]["promoted_sw"],
        },
        "blind_a_triage_enrichment_x": rep_a["triage_enrichment_prod_n3"]["error_rate_enrichment_x"],
        "blind_b_triage_enrichment_x": rep_b["triage_enrichment_prod_n5"]["error_rate_enrichment_x"],
    }
    (out_dir / "demo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 84)
    print(f"SYNTHETIC DEMO COMPLETE in {time.time() - t0:.1f}s -> {out_dir}")
    print(json.dumps(summary, indent=2))
    print("=" * 84)


if __name__ == "__main__":
    main()
