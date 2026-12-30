"""Production Inference CLI for Hard-Boundary Nickel Laterite Domaining.

Applies a trained Native 3-Domain (`LIM/SAP/BRK`) or Native 5-Domain (`OVB/LIM/SAP/BSAP/BRK`)
XGBoost + Monotonic Viterbi bundle to any new drillhole assay CSV, preserving all original
input columns and exporting:
  1. Interval predictions CSV (`--output`) with probabilities, confidence, and triage flags.
  2. Collapsed hard-boundary `from-to` contacts CSV (`_contacts.csv`).
  3. Dedicated risk-prioritized unsolved-interval review queue (`_unsolved.csv`).

Usage:
    python src/predict.py --input new_project.csv --output predictions.csv --model path/to/model.joblib
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import build_features
from prediction_flags import diagnose_unsolved_intervals, summarize_unsolved_flags
from preprocessing import load_with_original_columns
from viterbi import collapse_to_contacts, decode_dataset_viterbi


def predict_file(
    input_csv: str,
    output_csv: str,
    schema: str = "native3",
    contacts_csv: str | None = None,
    unsolved_csv: str | None = None,
    model_path: str | None = None,
    trans_weight: float | None = None,
    low_conf_threshold: float = 0.65,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Predict hard-boundary domains, flag unsolved intervals with reasons, and export tables."""
    if model_path is None:
        fname = f"{schema}_model.joblib"
        model_path = str(ROOT_DIR / "outputs" / "synthetic" / "models" / fname)

    bundle = joblib.load(model_path)
    model = bundle["model"]
    feature_names = bundle["feature_names"]
    domain_order = bundle["domain_order"]
    vit = bundle["viterbi"]
    w = vit["trans_weight"] if trans_weight is None else trans_weight

    df, orig_df = load_with_original_columns(input_csv, require_target=False, schema="raw")
    X, _ = build_features(df)
    X_model = X[feature_names]

    probs = model.predict_proba(X_model).astype(np.float32)

    pred_int = decode_dataset_viterbi(
        hole_ids=df["hole_id"].to_numpy(),
        probs=probs,
        log_init=vit["log_init"],
        log_trans=vit["log_trans"],
        trans_weight=w,
        init_weight=vit["init_weight"],
    )

    out_df = orig_df.copy()
    orig_lower_cols = {c.strip().lower() for c in out_df.columns}
    if "fe2o3" not in orig_lower_cols:
        out_df["fe2o3_calc"] = np.round(df["fe2o3"].to_numpy(), 4)
    out_df["umia"] = np.round(X["umia"].to_numpy(), 2)
    out_df["iol"] = np.round(X["iol"].to_numpy(), 2)
    out_df["pred_domain"] = pd.Series(pred_int).map(dict(enumerate(domain_order))).values
    for idx, d in enumerate(domain_order):
        out_df[f"prob_{d}"] = np.round(probs[:, idx], 4)

    chosen_prob = probs[np.arange(len(df)), pred_int]
    out_df["pred_confidence"] = np.round(chosen_prob, 4)

    diag_df = diagnose_unsolved_intervals(
        df=df,
        probs=probs,
        pred_int=pred_int,
        domain_order=domain_order,
        low_conf_threshold=low_conf_threshold,
    )
    out_df["unsolved_flag"] = diag_df["unsolved_flag"].values
    out_df["unsolved_severity"] = diag_df["unsolved_severity"].values
    out_df["unsolved_reason"] = diag_df["unsolved_reason"].values

    same_hole = df["hole_id"] == df["hole_id"].shift(1)
    out_df["is_contact"] = (same_hole & (out_df["pred_domain"] != out_df["pred_domain"].shift(1))).values

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    contacts_src = df[["hole_id", "depth_from", "depth_to"]].copy()
    contacts_src["pred_domain"] = out_df["pred_domain"].values
    contacts_df = collapse_to_contacts(contacts_src, domain_col="pred_domain")
    if contacts_csv is None:
        contacts_csv = str(out_path.with_name(out_path.stem + "_contacts.csv"))
    contacts_df.to_csv(contacts_csv, index=False)

    u_mask = out_df["unsolved_flag"].to_numpy()
    unsolved_df = out_df.loc[u_mask].copy()
    unsolved_df["_h"] = df.loc[u_mask, "hole_id"].values
    unsolved_df["_d"] = df.loc[u_mask, "depth_from"].values
    unsolved_df = (
        unsolved_df.sort_values(["unsolved_severity", "_h", "_d"], ascending=[True, True, True])
        .drop(columns=["_h", "_d"])
    )
    if unsolved_csv is None:
        unsolved_csv = str(out_path.with_name(out_path.stem + "_unsolved.csv"))
    unsolved_df.to_csv(unsolved_csv, index=False)

    summary = summarize_unsolved_flags(diag_df)
    print(
        f"Predicted {len(out_df):,} intervals across {df['hole_id'].nunique():,} drillholes | "
        f"{len(orig_df.columns)} original input columns preserved ({bundle.get('schema', schema)}: {' -> '.join(domain_order)})."
    )
    print(
        f"Unsolved / Flagged intervals: {summary['n_unsolved']:,} ({summary['pct_unsolved']:.2f}%) "
        f"[CRITICAL={summary['n_critical']:,}, REVIEW={summary['n_review']:,}]"
    )
    print(f"Saved full predictions -> {out_path}")
    print(f"Saved contacts table   -> {contacts_csv}")
    print(f"Saved unsolved table   -> {unsolved_csv}")
    return out_df, contacts_df, unsolved_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict nickel laterite hard-boundary domains with unsolved-interval triage.")
    parser.add_argument("--input", "-i", required=True, help="Path to input assay CSV file.")
    parser.add_argument("--output", "-o", required=True, help="Path to output interval predictions CSV.")
    parser.add_argument("--schema", "-s", choices=["native3", "native5"], default="native3", help="Native model schema.")
    parser.add_argument("--contacts", "-c", default=None, help="Optional path for hard-boundary from-to contacts CSV.")
    parser.add_argument("--unsolved", "-u", default=None, help="Optional path for unsolved-intervals QA/QC CSV.")
    parser.add_argument("--model", "-m", default=None, help="Path to trained .joblib model bundle.")
    parser.add_argument("--trans-weight", type=float, default=None, help="Optional override for Viterbi transition weight.")
    parser.add_argument("--review-threshold", type=float, default=0.65, help="Confidence threshold for LOW_CONFIDENCE flag.")
    args = parser.parse_args()

    predict_file(
        input_csv=args.input,
        output_csv=args.output,
        schema=args.schema,
        contacts_csv=args.contacts,
        unsolved_csv=args.unsolved,
        model_path=args.model,
        trans_weight=args.trans_weight,
        low_conf_threshold=args.review_threshold,
    )


if __name__ == "__main__":
    main()
