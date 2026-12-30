"""External Blind Deposit Evaluation, Dual Rollups, Metal Reconciliation & Triage Enrichment.

Evaluates frozen Gold-Only vs. Production models on unseen external drillhole deposits, reporting:
  1. Point estimates, drillhole-clustered 95% CIs, paired deltas, and continuity-corrected
     two-sided bootstrap p-values.
  2. Dual cross-schema rollups (`BSAP->BRK` economic vs. `BSAP->SAP` lithological) with both
     contact MAE and signed contact depth errors (`pred_depth - manual_depth`, + = deeper).
  3. Meterage-weighted confusion matrices & contained-Ni reconciliation tables.
  4. Deterministic 6-rule uncertainty triage error-rate enrichment diagnostics.
  5. Optional assay-missingness stratification (`Al2O3` present vs. missing) and strictly
     prefix-disjoint sub-block verification.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import build_features
from metrics import (
    compute_metal_reconciliation,
    meterage_confusion_matrix,
    stratigraphic_reversal_stats,
)
from prediction_flags import compute_triage_enrichment
from preprocessing import DOMAIN_ORDER_3, DOMAIN_ORDER_5, load_and_clean_assays
from stat_gate import (
    format_boot_p,
    hole_bootstrap_macro_f1,
    paired_contact_bootstrap,
    paired_hole_bootstrap,
    paired_signed_contact_errors,
)
from viterbi import decode_dataset_viterbi


def predict_bundle(bundle: dict, df: pd.DataFrame, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Run XGBoost probability prediction + exact monotonic Viterbi decoding from a saved bundle."""
    model = bundle["model"]
    feat_names = bundle["feature_names"]
    vit = bundle["viterbi"]
    probs = model.predict_proba(X[feat_names]).astype(np.float32)
    pred_int = decode_dataset_viterbi(
        hole_ids=df["hole_id"].to_numpy(),
        probs=probs,
        log_init=vit["log_init"],
        log_trans=vit["log_trans"],
        trans_weight=vit["trans_weight"],
        init_weight=vit["init_weight"],
    )
    return pred_int, probs


def _fmt_ci(val: float, ci: list[float], pct: bool = False) -> str:
    if pct:
        return f"{val*100:.2f}% [{ci[0]*100:.2f}%, {ci[1]*100:.2f}%]"
    return f"{val:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]"


def eval_model_pair(
    hole_ids: np.ndarray,
    depth_to: np.ndarray,
    lengths: np.ndarray,
    y_true: np.ndarray,
    pred_gold: np.ndarray,
    pred_prod: np.ndarray,
    domain_order: list[str],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Evaluate baseline vs. candidate predictions with paired hole-clustered CIs, contact MAE, and signed bias."""
    n_cls = len(domain_order)
    same_model = bool(np.array_equal(pred_gold, pred_prod))
    c_boot = paired_contact_bootstrap(
        hole_ids, depth_to, y_true, pred_gold, pred_prod, domain_order=domain_order, n_boot=n_boot, seed=seed
    )
    for ck in c_boot:
        c_boot[ck]["mae_p_fmt"] = format_boot_p(c_boot[ck]["mae_p_value"], n_boot)

    signed_c = paired_signed_contact_errors(
        hole_ids, depth_to, y_true, pred_gold, pred_prod, domain_order=domain_order, n_boot=n_boot, seed=seed
    )

    if same_model:
        single = hole_bootstrap_macro_f1(
            hole_ids, y_true, pred_prod, n_classes=n_cls, n_boot=n_boot, seed=seed, lengths=lengths
        )
        return {"identical_models": True, "single": single, "contacts": c_boot, "signed_contacts": signed_c}

    paired = paired_hole_bootstrap(
        hole_ids, y_true, pred_gold, pred_prod, n_classes=n_cls, n_boot=n_boot, seed=seed,
        lengths=lengths, domain_order=domain_order,
    )
    paired["p_fmt"] = format_boot_p(paired["p_value"], n_boot)
    paired["accuracy_p_fmt"] = format_boot_p(paired["accuracy_p_value"], n_boot)
    if "len_weighted_acc_p_value" in paired:
        paired["len_weighted_acc_p_fmt"] = format_boot_p(paired["len_weighted_acc_p_value"], n_boot)
    for cname in paired["per_class_f1"]:
        paired["per_class_f1"][cname]["p_fmt"] = format_boot_p(paired["per_class_f1"][cname]["p_value"], n_boot)
    return {"identical_models": False, "paired": paired, "contacts": c_boot, "signed_contacts": signed_c}


def stratify_by_al2o3(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    domain_order: list[str],
) -> dict:
    """Stratify accuracy, Macro-F1, and per-class F1 by Al2O3 availability."""
    al_na = df["al2o3"].isna().to_numpy()
    labels = list(range(len(domain_order)))
    out = {}
    for lbl, mask in [("al2o3_present", ~al_na), ("al2o3_missing", al_na)]:
        if int(mask.sum()) == 0:
            continue
        yt, yp = y_true[mask], y_pred[mask]
        pf1 = f1_score(yt, yp, average=None, labels=labels, zero_division=0)
        out[lbl] = {
            "n_rows": int(mask.sum()),
            "pct_rows": round(float(mask.mean() * 100.0), 2),
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "macro_f1": round(float(f1_score(yt, yp, average="macro", labels=labels, zero_division=0)), 4),
            "per_class_f1": {domain_order[i]: round(float(pf1[i]), 4) for i in range(len(domain_order))},
        }
    return out


def evaluate_blind_deposit(
    csv_path: Path,
    gold3_path: Path | None = None,
    prod3_path: Path | None = None,
    gold5_path: Path | None = None,
    prod5_path: Path | None = None,
    n_boot: int = 2000,
    seed: int = 42,
    gold_train_prefixes: set[str] | None = None,
) -> dict:
    """Evaluate frozen Native 3 and/or Native 5 model pairs on an unseen external blind CSV."""
    df = load_and_clean_assays(str(csv_path), require_target=True, schema="raw")
    X, _ = build_features(df)

    hole_ids = df["hole_id"].to_numpy()
    depth_to = df["depth_to"].to_numpy(dtype=np.float64)
    lengths = np.maximum((df["depth_to"] - df["depth_from"]).to_numpy(dtype=np.float64), 0.0)
    raw_dom = df["domain_raw"].astype(str).str.strip().str.upper()
    uniq_doms = set(raw_dom.unique())
    is_5dom_gt = ("BSAP" in uniq_doms) or ("OVB" in uniq_doms)

    dmap3 = {d: i for i, d in enumerate(DOMAIN_ORDER_3)}
    dmap5 = {d: i for i, d in enumerate(DOMAIN_ORDER_5)}

    y_true3_sap = raw_dom.replace({"DIST": "LIM", "OVB": "LIM", "BSAP": "SAP"}).map(dmap3).to_numpy(dtype=np.int8)
    y_true3_brk = raw_dom.replace({"DIST": "LIM", "OVB": "LIM", "BSAP": "BRK"}).map(dmap3).to_numpy(dtype=np.int8)

    out: dict = {
        "deposit": csv_path.name,
        "n_rows": int(len(df)),
        "n_holes": int(df["hole_id"].nunique()),
        "total_meters": round(float(lengths.sum()), 1),
        "ground_truth_schema": "5-domain" if is_5dom_gt else "3-domain",
    }

    has_n3 = gold3_path is not None and prod3_path is not None and gold3_path.exists() and prod3_path.exists()
    has_n5 = gold5_path is not None and prod5_path is not None and gold5_path.exists() and prod5_path.exists()

    if has_n3:
        b_g3, b_p3 = joblib.load(gold3_path), joblib.load(prod3_path)
        pred_g3, _ = predict_bundle(b_g3, df, X)
        pred_p3, probs_p3 = predict_bundle(b_p3, df, X)
        out["reversals_prod_n3"] = stratigraphic_reversal_stats(hole_ids, pred_p3)["total_backward_transitions"]
        out["native3_meta"] = {
            "gold_sw": float(b_g3.get("silver_weight", 0.0)),
            "prod_sw": float(b_p3.get("silver_weight", 0.0)),
        }
        if is_5dom_gt:
            out["native3_rollup_BSAP_to_SAP"] = eval_model_pair(
                hole_ids, depth_to, lengths, y_true3_sap, pred_g3, pred_p3, DOMAIN_ORDER_3, n_boot=n_boot, seed=seed
            )
            out["native3_rollup_BSAP_to_BRK"] = eval_model_pair(
                hole_ids, depth_to, lengths, y_true3_brk, pred_g3, pred_p3, DOMAIN_ORDER_3, n_boot=n_boot, seed=seed
            )
        else:
            out["native3"] = eval_model_pair(
                hole_ids, depth_to, lengths, y_true3_sap, pred_g3, pred_p3, DOMAIN_ORDER_3, n_boot=n_boot, seed=seed
            )
            out["meterage_cm_prod_n3"] = meterage_confusion_matrix(y_true3_sap, pred_p3, lengths, DOMAIN_ORDER_3)
            out["metal_reconciliation_prod_n3"] = compute_metal_reconciliation(df, lengths, y_true3_sap, pred_p3, DOMAIN_ORDER_3)
            out["triage_enrichment_prod_n3"] = compute_triage_enrichment(df, probs_p3, pred_p3, y_true3_sap, DOMAIN_ORDER_3)

    if has_n5:
        b_g5, b_p5 = joblib.load(gold5_path), joblib.load(prod5_path)
        pred_g5, _ = predict_bundle(b_g5, df, X)
        pred_p5, probs_p5 = predict_bundle(b_p5, df, X)
        out["reversals_prod_n5"] = stratigraphic_reversal_stats(hole_ids, pred_p5)["total_backward_transitions"]
        out["native5_meta"] = {
            "gold_sw": float(b_g5.get("silver_weight", 0.0)),
            "prod_sw": float(b_p5.get("silver_weight", 0.0)),
        }
        if is_5dom_gt:
            y_true5 = raw_dom.replace({"DIST": "OVB"}).map(dmap5).to_numpy(dtype=np.int8)
            out["native5_direct"] = eval_model_pair(
                hole_ids, depth_to, lengths, y_true5, pred_g5, pred_p5, DOMAIN_ORDER_5, n_boot=n_boot, seed=seed
            )
            out["meterage_cm_prod_n5"] = meterage_confusion_matrix(y_true5, pred_p5, lengths, DOMAIN_ORDER_5)
            out["metal_reconciliation_prod_n5"] = compute_metal_reconciliation(df, lengths, y_true5, pred_p5, DOMAIN_ORDER_5)
            out["triage_enrichment_prod_n5"] = compute_triage_enrichment(df, probs_p5, pred_p5, y_true5, DOMAIN_ORDER_5)
            out["al2o3_stratification_prod_n5"] = stratify_by_al2o3(df, y_true5, pred_p5, DOMAIN_ORDER_5)

            if gold_train_prefixes:
                disj_mask = ~df["project_prefix"].isin(gold_train_prefixes).to_numpy()
                if 0 < int(disj_mask.sum()) < len(df):
                    out["strictly_prefix_disjoint_subblock"] = {
                        "n_rows": int(disj_mask.sum()),
                        "pct_rows": round(float(disj_mask.mean() * 100.0), 2),
                        "n_holes": int(df.loc[disj_mask, "hole_id"].nunique()),
                        "native5_direct": eval_model_pair(
                            hole_ids[disj_mask], depth_to[disj_mask], lengths[disj_mask],
                            y_true5[disj_mask], pred_g5[disj_mask], pred_p5[disj_mask],
                            DOMAIN_ORDER_5, n_boot=n_boot, seed=seed,
                        ),
                    }
        else:
            g5_s = pd.Series(pred_g5).map(dict(enumerate(DOMAIN_ORDER_5)))
            p5_s = pd.Series(pred_p5).map(dict(enumerate(DOMAIN_ORDER_5)))
            g5_brk = g5_s.replace({"OVB": "LIM", "BSAP": "BRK"}).map(dmap3).to_numpy(dtype=np.int8)
            p5_brk = p5_s.replace({"OVB": "LIM", "BSAP": "BRK"}).map(dmap3).to_numpy(dtype=np.int8)
            g5_sap = g5_s.replace({"OVB": "LIM", "BSAP": "SAP"}).map(dmap3).to_numpy(dtype=np.int8)
            p5_sap = p5_s.replace({"OVB": "LIM", "BSAP": "SAP"}).map(dmap3).to_numpy(dtype=np.int8)

            out["native5_rollup_BSAP_to_BRK"] = eval_model_pair(
                hole_ids, depth_to, lengths, y_true3_sap, g5_brk, p5_brk, DOMAIN_ORDER_3, n_boot=n_boot, seed=seed
            )
            out["native5_rollup_BSAP_to_SAP"] = eval_model_pair(
                hole_ids, depth_to, lengths, y_true3_sap, g5_sap, p5_sap, DOMAIN_ORDER_3, n_boot=n_boot, seed=seed
            )

    return out


def format_markdown_report(reports: list[dict], n_boot: int) -> str:
    """Format blind evaluation results into Markdown summary tables."""
    lines = [
        "# External Blind Deposit Evaluation Report (Drillhole-Clustered 95% CIs)",
        f"*Paired drillhole-clustered bootstrap (B = {n_boot:,} resamples; continuity-corrected two-sided p-values).*",
        "",
    ]

    for rep in reports:
        lines.append(
            f"## Blind Deposit: `{rep['deposit']}` "
            f"({rep['n_rows']:,} intervals, {rep['n_holes']:,} holes, {rep['total_meters']:,.1f} m, {rep['ground_truth_schema']})"
        )
        lines.append("")
        lines.append("| Evaluation | Gold-Only [95% CI] | Production Model [95% CI] | Paired Delta [95% CI] | p |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")

        def _add_block(label: str, blk: dict, sw_prod: float) -> None:
            if blk["identical_models"]:
                s = blk["single"]
                lines.append(f"| **{label} Macro-F1** (Gold sw=0.0) | {_fmt_ci(s['macro_f1'], s['macro_f1_ci95'])} | *(same)* | `0.0000` | - |")
                lines.append(f"| **{label} Len-W Acc** | {_fmt_ci(s['len_weighted_acc'], s['len_weighted_acc_ci95'], pct=True)} | *(same)* | `0.00%` | - |")
                for ck, cv in blk["contacts"].items():
                    if np.isfinite(cv["paired_base_mae_m"]):
                        cname = ck.replace("_contact", "").replace("_", "/")
                        lines.append(f"| **{label} {cname} MAE** | `{cv['paired_base_mae_m']:.3f} m` (`{cv['base_within_1m_pct']:.1f}% <=1m`) | *(same)* | `0.000 m` | - |")
            else:
                p = blk["paired"]
                lines.append(f"| **{label} Macro-F1** (sw={sw_prod}) | {_fmt_ci(p['base_macro_f1'], p['base_macro_f1_ci95'])} | **{_fmt_ci(p['cand_macro_f1'], p['cand_macro_f1_ci95'])}** | **`{p['delta_macro_f1']:+.4f}`** [{p['delta_ci95'][0]:+.4f}, {p['delta_ci95'][1]:+.4f}] | p {p['p_fmt']} |")
                lines.append(f"| **{label} Len-W Acc** | {_fmt_ci(p['base_len_weighted_acc'], p['base_len_weighted_acc_ci95'], pct=True)} | **{_fmt_ci(p['cand_len_weighted_acc'], p['cand_len_weighted_acc_ci95'], pct=True)}** | **`{p['delta_len_weighted_acc']*100:+.2f}%`** | p {p['len_weighted_acc_p_fmt']} |")
                for ck, cv in blk["contacts"].items():
                    if np.isfinite(cv["delta_mae_m"]):
                        cname = ck.replace("_contact", "").replace("_", "/")
                        lines.append(f"| **{label} {cname} MAE** | `{cv['base_mae_m']:.3f} m` | **`{cv['cand_mae_m']:.3f} m`** | `{cv['delta_mae_m']:+.3f} m` | p {cv['mae_p_fmt']} |")

        if "native3" in rep:
            _add_block("Native 3", rep["native3"], rep["native3_meta"]["prod_sw"])
        if "native3_rollup_BSAP_to_SAP" in rep:
            _add_block("Native 3 (BSAP->SAP)", rep["native3_rollup_BSAP_to_SAP"], rep["native3_meta"]["prod_sw"])
            _add_block("Native 3 (BSAP->BRK)", rep["native3_rollup_BSAP_to_BRK"], rep["native3_meta"]["prod_sw"])
        if "native5_direct" in rep:
            _add_block("Native 5", rep["native5_direct"], rep["native5_meta"]["prod_sw"])
        if "native5_rollup_BSAP_to_BRK" in rep:
            _add_block("Native 5 (BSAP->BRK)", rep["native5_rollup_BSAP_to_BRK"], rep["native5_meta"]["prod_sw"])
            _add_block("Native 5 (BSAP->SAP)", rep["native5_rollup_BSAP_to_SAP"], rep["native5_meta"]["prod_sw"])
        lines.append("")

        rec_key = "metal_reconciliation_prod_n5" if "metal_reconciliation_prod_n5" in rep else "metal_reconciliation_prod_n3"
        if rec_key in rep:
            rec = rep[rec_key]
            lines.append(f"### Meterage, Grade & Relative Contained-Ni Reconciliation (`{rep['deposit']}`)")
            lines.append("")
            lines.append("| Domain | Manual m (% m) | Model m (% m) | Delta m (%) | Manual Ni% | Model Ni% | Delta Contained Ni (%) |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            for dname, dv in rec["by_domain"].items():
                ma, mo = dv["manual"], dv["model"]
                dm = f"{dv['delta_meters_rel_pct']:+.2f}%" if dv["delta_meters_rel_pct"] is not None else "n/a"
                dni = f"{dv['delta_contained_ni_rel_pct']:+.2f}%" if dv["delta_contained_ni_rel_pct"] is not None else "n/a"
                m_ni = f"{ma['mean_ni_pct']:.3f}%" if ma["mean_ni_pct"] is not None else "n/a"
                p_ni = f"{mo['mean_ni_pct']:.3f}%" if mo["mean_ni_pct"] is not None else "n/a"
                lines.append(
                    f"| `{dname}` | `{ma['meters']:,.1f}` ({ma['pct_meters']:.2f}%) | `{mo['meters']:,.1f}` ({mo['pct_meters']:.2f}%) | "
                    f"`{dm}` | `{m_ni}` | `{p_ni}` | `{dni}` |"
                )
            lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="External blind deposit evaluation with dual rollups, reconciliation & triage.")
    parser.add_argument("--blind-csv", nargs="+", required=True, help="One or more external blind deposit CSV files.")
    parser.add_argument("--schema", choices=["both", "native3", "native5"], default="both")
    parser.add_argument("--gold-model", default=None, help="Gold-only model path when --schema is native3 or native5.")
    parser.add_argument("--prod-model", default=None, help="Production model path when --schema is native3 or native5.")
    parser.add_argument("--gold-model-n3", default=str(ROOT_DIR / "outputs" / "synthetic" / "models" / "native3_gold_only_model.joblib"))
    parser.add_argument("--prod-model-n3", default=str(ROOT_DIR / "outputs" / "synthetic" / "models" / "native3_model.joblib"))
    parser.add_argument("--gold-model-n5", default=str(ROOT_DIR / "outputs" / "synthetic" / "models" / "native5_gold_only_model.joblib"))
    parser.add_argument("--prod-model-n5", default=str(ROOT_DIR / "outputs" / "synthetic" / "models" / "native5_model.joblib"))
    parser.add_argument("--gold-train-csv", default=None, help="Optional Gold training CSV to identify prefix-disjoint sub-blocks.")
    parser.add_argument("--n-boot", type=int, default=2000, help="Bootstrap resamples.")
    parser.add_argument("--out-dir", default=str(ROOT_DIR / "outputs" / "synthetic" / "blind_eval"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    g3 = Path(args.gold_model) if (args.schema == "native3" and args.gold_model) else (Path(args.gold_model_n3) if args.schema in ("both", "native3") else None)
    p3 = Path(args.prod_model) if (args.schema == "native3" and args.prod_model) else (Path(args.prod_model_n3) if args.schema in ("both", "native3") else None)
    g5 = Path(args.gold_model) if (args.schema == "native5" and args.gold_model) else (Path(args.gold_model_n5) if args.schema in ("both", "native5") else None)
    p5 = Path(args.prod_model) if (args.schema == "native5" and args.prod_model) else (Path(args.prod_model_n5) if args.schema in ("both", "native5") else None)

    gold_prefixes = None
    if args.gold_train_csv and Path(args.gold_train_csv).exists():
        df_hdr = load_and_clean_assays(args.gold_train_csv, require_target=False, schema="raw")
        gold_prefixes = set(df_hdr["project_prefix"].unique())

    reports = []
    for p in args.blind_csv:
        csv_p = Path(p)
        print(f"Evaluating blind deposit: {csv_p} (n_boot={args.n_boot})...")
        rep = evaluate_blind_deposit(
            csv_p, gold3_path=g3, prod3_path=p3, gold5_path=g5, prod5_path=p5,
            n_boot=args.n_boot, seed=42, gold_train_prefixes=gold_prefixes,
        )
        reports.append(rep)

    md_text = format_markdown_report(reports, n_boot=args.n_boot)
    print("\n" + md_text)
    with open(out_dir / "blind_eval_report.json", "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=2)
    (out_dir / "blind_eval_report.md").write_text(md_text, encoding="utf-8")
    print(f"Saved blind evaluation report -> {out_dir}")


if __name__ == "__main__":
    main()
