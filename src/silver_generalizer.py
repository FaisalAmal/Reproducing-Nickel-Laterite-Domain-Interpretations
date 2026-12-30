"""Silver-Label Auto-Generalizer & Double-Gate QA/QC for Unlabeled Field Lithology Portfolios.

Converts raw field `domain_logging` in an unlabeled drillhole portfolio into strictly monotonic,
hard-boundary silver training labels for Native 3-Domain (`LIM/SAP/BRK`) and Native 5-Domain
(`OVB/LIM/SAP/BSAP/BRK`) using ONLY a fold-local Gold teacher model (zero cross-fold leakage):
  1. Deduplicates depth intervals, normalizes `core_recovery` (auto-detecting 0-100% vs 0-1),
     and quarantines `<EMPTY>`, `MISSING`, `VOID`, `NS`, `MT`, `TRP`, and any unsupported raw code.
  2. Bridges explicitly logged corestones (`CST`) via stratigraphic enclosure (`<= 3.0 m`
     enclosed inherits host & is protected as `VALID_COMPLEXITY`; touching `BRK`/EOH -> `BRK`).
  3. Quarantines macro non-`CST` stratigraphic reversal holes.
  4. Applies log-constrained monotonic Viterbi mapping:
     - Native 3: `OB`/`LIM` -> `LIM`; `FSAP` -> `{LIM, SAP}`; `SAP` -> `SAP`;
                 `RSAP` -> `{SAP, BRK}`; `BRK` -> `BRK`.
     - Native 5: `OB` -> `{OVB, LIM}`; `LIM` -> `{OVB (only if p_OVB > 0.85), LIM}`;
                 `FSAP` -> `{LIM, SAP}`; `SAP`/`RSAP` -> `{SAP, BSAP}`; `BRK` -> `BRK`.
  5. Runs `source_qaqc.py` double-gate filtering (with `core_rec < 0.70` protection) while
     protecting bridged `CST` corestones as `VALID_COMPLEXITY`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import build_features
from preprocessing import (
    ASSAY_COLUMNS,
    DOMAIN_ORDER_3,
    DOMAIN_ORDER_5,
    FE_TO_FE2O3,
    extract_project_prefix,
    normalize_core_recovery,
)
from source_qaqc import compute_weathering_indices, run_source_qaqc, summarize_qaqc
from viterbi import decode_hole_viterbi

# Macro-stratigraphic rank for non-CST raw logging monotonicity check
LOG_RANK = {
    "OB": 0,
    "LIM": 0,
    "FSAP": 1,
    "SAP": 1,
    "RSAP": 1,
    "BRK": 2,
}
INVALID_LOG_CODES = {"<EMPTY>", "MISSING", "VOID", "NS", "MT", "TRP"}
SUPPORTED_RAW_LOG_CODES = set(LOG_RANK.keys()) | {"CST"}


ALLOWED_MAP_N3 = {
    "OB": [0],            # LIM
    "LIM": [0],           # LIM
    "FSAP": [0, 1],       # Split bimodal FSAP across Mg-discontinuity into LIM vs SAP
    "SAP": [1],           # SAP
    "RSAP": [1, 2],       # Split bimodal RSAP into mineralized SAP vs barren BRK
    "BRK": [2],           # Physical BRK locked
}

ALLOWED_MAP_N5 = {
    "OB": [0, 1],         # OVB or LIM
    "LIM": [0, 1],        # OVB only if prob_n5_OVB > 0.85, else LIM (ambiguous collar down-weighted)
    "FSAP": [1, 2],       # Split bimodal FSAP into LIM vs SAP
    "SAP": [2, 3],        # Mineralized SAP vs low-grade basal BSAP
    "RSAP": [2, 3],       # Mineralized SAP vs rocky basal BSAP (preserves physical BRK boundary)
    "BRK": [4],           # Physical BRK locked
}


def load_unlabeled_logging_clean(csv_path: str) -> pd.DataFrame:
    """Load an unlabeled raw-logging drillhole CSV with cleaned assays, normalized Core_Rec, and weather indices."""
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = [c.strip().lower() for c in df.columns]

    df["hole_id"] = df["hole_id"].astype(str).str.strip()
    df["depth_from"] = pd.to_numeric(df["depth_from"], errors="coerce")
    df["depth_to"] = pd.to_numeric(df["depth_to"], errors="coerce")

    if "fe" in df.columns:
        fe_vals = pd.to_numeric(df["fe"], errors="coerce").astype("float32")
        fe_vals = fe_vals.where(fe_vals >= 0, np.nan)
    else:
        fe_vals = pd.Series(np.nan, index=df.index, dtype="float32")

    for col in ASSAY_COLUMNS:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").astype("float32")
            df[col] = vals.where(vals >= 0, np.nan)
        elif col == "fe2o3":
            df[col] = (fe_vals * np.float32(FE_TO_FE2O3)).astype("float32")
        else:
            df[col] = np.float32(np.nan)

    if "fe2o3" in df.columns and fe_vals.notna().any():
        df["fe2o3"] = df["fe2o3"].fillna(fe_vals * np.float32(FE_TO_FE2O3)).astype("float32")

    if "core_recovery" in df.columns:
        df["core_rec"] = normalize_core_recovery(df["core_recovery"])
    elif "core_rec" in df.columns:
        df["core_rec"] = normalize_core_recovery(df["core_rec"])
    else:
        df["core_rec"] = np.float32(np.nan)

    if "domain_logging" not in df.columns:
        raise ValueError("Unlabeled portfolio CSV must contain a `domain_logging` column.")

    raw_log = df["domain_logging"].fillna("<EMPTY>").astype(str).str.strip().str.upper()
    raw_log = raw_log.replace({"": "<EMPTY>", "NAN": "<EMPTY>", "NONE": "<EMPTY>"})
    df["domain_logging_clean"] = raw_log

    df = df.sort_values(["hole_id", "depth_from", "depth_to"], kind="mergesort").reset_index(drop=True)
    df["project_prefix"] = extract_project_prefix(df["hole_id"])
    df = compute_weathering_indices(df)
    return df


def load_unlabeled_logging_dedup(csv_path: str) -> pd.DataFrame:
    """Load unlabeled raw-logging CSV and deduplicate exact (hole_id, depth_from, depth_to) rows."""
    df_full = load_unlabeled_logging_clean(csv_path)
    return df_full.drop_duplicates(subset=["hole_id", "depth_from", "depth_to"], keep="first").reset_index(drop=True)


def bridge_cst_and_check_monotonicity(
    df: pd.DataFrame,
    gold_probs: np.ndarray,
    max_cst_enclosed_m: float = 3.0,
    schema: str = "native3",
) -> tuple[pd.DataFrame, dict]:
    """Bridge `CST` runs via stratigraphic enclosure and identify non-CST macro reversal holes."""
    n = len(df)
    hole_ids = df["hole_id"].to_numpy()
    raw_log = df["domain_logging_clean"].to_numpy()
    thk = np.maximum((df["depth_to"] - df["depth_from"]).to_numpy(dtype=np.float64), 0.0)

    bridged_log = raw_log.copy()
    is_bridged_cst = np.zeros(n, dtype=bool)
    cst_on_contact = np.zeros(n, dtype=bool)
    non_cst_rev_hole = np.zeros(n, dtype=bool)
    invalid_row = np.isin(raw_log, list(INVALID_LOG_CODES)) | (~np.isin(raw_log, list(SUPPORTED_RAW_LOG_CODES)))

    change = np.flatnonzero(hole_ids[1:] != hole_ids[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [n]))

    stats = {
        "cst_enclosed_bridged_runs": 0,
        "cst_enclosed_bridged_rows": 0,
        "cst_to_brk_runs": 0,
        "cst_to_brk_rows": 0,
        "cst_contact_runs": 0,
        "cst_contact_rows": 0,
        "cst_thick_internal_runs": 0,
        "cst_thick_internal_rows": 0,
        "non_cst_reversal_holes": 0,
    }

    for hs, he in zip(starts, ends):
        h_log = raw_log[hs:he]
        h_thk = thk[hs:he]
        L = he - hs

        i = 0
        while i < L:
            if h_log[i] != "CST":
                i += 1
                continue
            j = i + 1
            while j < L and h_log[j] == "CST":
                j += 1

            run_thk = float(h_thk[i:j].sum())
            up_code = None
            for k in range(i - 1, -1, -1):
                if h_log[k] != "CST" and h_log[k] not in INVALID_LOG_CODES:
                    up_code = h_log[k]
                    break
            dn_code = None
            for k in range(j, L):
                if h_log[k] != "CST" and h_log[k] not in INVALID_LOG_CODES:
                    dn_code = h_log[k]
                    break

            g_s, g_e = hs + i, hs + j

            if up_code is not None and dn_code is not None and up_code == dn_code and run_thk <= max_cst_enclosed_m:
                bridged_log[g_s:g_e] = up_code
                is_bridged_cst[g_s:g_e] = True
                stats["cst_enclosed_bridged_runs"] += 1
                stats["cst_enclosed_bridged_rows"] += (j - i)
            elif (dn_code == "BRK") or (dn_code is None):
                bridged_log[g_s:g_e] = "BRK"
                stats["cst_to_brk_runs"] += 1
                stats["cst_to_brk_rows"] += (j - i)
            elif up_code is None:
                bridged_log[g_s:g_e] = dn_code if run_thk <= max_cst_enclosed_m else "BRK"
                cst_on_contact[g_s:g_e] = True
                stats["cst_contact_runs"] += 1
                stats["cst_contact_rows"] += (j - i)
            elif up_code == dn_code and run_thk > max_cst_enclosed_m:
                bridged_log[g_s:g_e] = up_code
                cst_on_contact[g_s:g_e] = True
                stats["cst_thick_internal_runs"] += 1
                stats["cst_thick_internal_rows"] += (j - i)
            else:
                mean_p = gold_probs[g_s:g_e].mean(axis=0)
                if schema == "native5":
                    p_lim = float(mean_p[0] + mean_p[1])
                    p_sap = float(mean_p[2])
                else:
                    p_lim = float(mean_p[0])
                    p_sap = float(mean_p[1])
                if up_code in ("OB", "LIM") and p_lim >= p_sap:
                    bridged_log[g_s:g_e] = up_code
                else:
                    bridged_log[g_s:g_e] = dn_code
                cst_on_contact[g_s:g_e] = True
                stats["cst_contact_runs"] += 1
                stats["cst_contact_rows"] += (j - i)
            i = j

        h_br = bridged_log[hs:he]
        prev_r = -1
        has_rev = False
        for k in range(L):
            r = LOG_RANK.get(h_br[k], -1)
            if r < 0:
                continue
            if r < prev_r:
                has_rev = True
                break
            prev_r = r
        if has_rev:
            non_cst_rev_hole[hs:he] = True
            stats["non_cst_reversal_holes"] += 1

    out = df.copy()
    out["log_bridged"] = bridged_log
    out["is_bridged_cst"] = is_bridged_cst
    out["cst_on_contact"] = cst_on_contact
    out["non_cst_rev_hole"] = non_cst_rev_hole
    out["invalid_log_row"] = invalid_row
    return out, stats


def decode_log_constrained_silver(
    hole_ids: np.ndarray,
    log_bridged: np.ndarray,
    gold_probs: np.ndarray,
    log_init: np.ndarray,
    log_trans: np.ndarray,
    trans_weight: float,
    allowed_map: dict[str, list[int]],
    schema: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Run strictly monotonic Viterbi constrained by physical `log_bridged` allowed target states."""
    n, K = gold_probs.shape
    eps = 1e-7
    log_p = np.log(np.clip(gold_probs, eps, 1.0)).astype(np.float64)
    ambig_mult = np.ones(n, dtype=np.float32)

    PENALTY = -25.0
    constrained_lp = np.full((n, K), PENALTY, dtype=np.float64)

    for code, allowed_idxs in allowed_map.items():
        m = log_bridged == code
        if not m.any():
            continue
        if len(allowed_idxs) == 1:
            constrained_lp[m, allowed_idxs[0]] = 0.0
        else:
            for idx in allowed_idxs:
                constrained_lp[m, idx] = log_p[m, idx]

    # Native 5 OVB/LIM protection when OVB is absent in raw exploration logs:
    # allow LIM -> OVB only if prob_OVB > 0.85, and down-weight ambiguous surface LIM (0.25..0.85) to 0.25.
    if schema == "native5":
        lim_mask = log_bridged == "LIM"
        p_ovb = gold_probs[:, 0]
        no_ovb = lim_mask & (p_ovb <= 0.85)
        constrained_lp[no_ovb, 0] = PENALTY
        constrained_lp[no_ovb, 1] = 0.0
        hi_ovb = lim_mask & (p_ovb > 0.85)
        constrained_lp[hi_ovb, 0] = log_p[hi_ovb, 0]
        constrained_lp[hi_ovb, 1] = log_p[hi_ovb, 1]
        amb_ovb = lim_mask & (p_ovb > 0.25) & (p_ovb <= 0.85)
        ambig_mult[amb_ovb] = 0.25

    inv_mask = np.isin(log_bridged, list(INVALID_LOG_CODES)) | (~np.isin(log_bridged, list(allowed_map.keys())))
    if inv_mask.any():
        constrained_lp[inv_mask] = log_p[inv_mask]

    change = np.flatnonzero(hole_ids[1:] != hole_ids[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [n]))

    silver_int = np.empty(n, dtype=np.int8)
    for hs, he in zip(starts, ends):
        silver_int[hs:he] = decode_hole_viterbi(
            log_probs=constrained_lp[hs:he],
            log_init=log_init,
            log_trans=log_trans,
            trans_weight=trans_weight,
            init_weight=0.5,
        )

    return silver_int, ambig_mult


def generate_silver_from_teacher(
    df_u_dedup: pd.DataFrame,
    teacher_probs: np.ndarray,
    log_init: np.ndarray,
    log_trans: np.ndarray,
    schema: str,
    max_cst_enclosed_m: float = 3.0,
    low_rec_weight: float = 0.5,
    strictness_shift: float = 0.0,
    trans_weight: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Generate leak-free, log-constrained monotonic silver labels & Double-Gate QA/QC weights."""
    domain_order = DOMAIN_ORDER_3 if schema == "native3" else DOMAIN_ORDER_5
    allowed_map = ALLOWED_MAP_N3 if schema == "native3" else ALLOWED_MAP_N5

    df_br, cst_stats = bridge_cst_and_check_monotonicity(
        df_u_dedup, teacher_probs, max_cst_enclosed_m=max_cst_enclosed_m, schema=schema
    )
    hole_ids = df_br["hole_id"].to_numpy()
    log_br = df_br["log_bridged"].to_numpy()

    silver_int, amb_mult = decode_log_constrained_silver(
        hole_ids=hole_ids,
        log_bridged=log_br,
        gold_probs=teacher_probs,
        log_init=log_init,
        log_trans=log_trans,
        trans_weight=trans_weight,
        allowed_map=allowed_map,
        schema=schema,
    )

    silver_str = pd.Series(silver_int).map(dict(enumerate(domain_order))).to_numpy()
    df_br["_silver_tmp"] = silver_str

    qdf = run_source_qaqc(
        df_br,
        domain_col="_silver_tmp",
        domain_order=domain_order,
        max_corestone_thickness_m=max_cst_enclosed_m,
        low_rec_weight=low_rec_weight,
        strictness_shift=strictness_shift,
    )
    tier = qdf["qaqc_tier"].to_numpy().copy()
    w = qdf["qaqc_weight"].to_numpy(dtype=np.float32).copy()

    cst_prot = (
        df_br["is_bridged_cst"].to_numpy()
        & (~df_br["non_cst_rev_hole"].to_numpy())
        & (~df_br["invalid_log_row"].to_numpy())
    )
    tier[cst_prot] = "VALID_COMPLEXITY"
    w[cst_prot] = 1.0

    w = np.where(df_br["cst_on_contact"].to_numpy(), np.minimum(w, 0.5), w)
    w = (w * amb_mult).astype(np.float32)

    quar = df_br["non_cst_rev_hole"].to_numpy() | df_br["invalid_log_row"].to_numpy()
    tier[quar] = "HUMAN_ERROR"
    w[quar] = 0.0

    summary = {
        "n_rows": int(len(df_u_dedup)),
        "usable_rows": int((w > 0.0).sum()),
        "quarantined_rows": int((w <= 0.0).sum()),
        "cst_stats": cst_stats,
        "tier_counts": pd.Series(tier).value_counts().to_dict(),
        "label_counts": pd.Series(silver_str).value_counts().to_dict(),
    }
    return silver_int, w, tier, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate silver-generalized labels from raw field lithology logging.")
    parser.add_argument("--unlabeled-csv", default=str(ROOT_DIR / "data" / "synthetic" / "portfolio_u.csv"))
    parser.add_argument("--gold-model-n3", default=str(ROOT_DIR / "outputs" / "synthetic" / "models" / "native3_gold_only_model.joblib"))
    parser.add_argument("--gold-model-n5", default=str(ROOT_DIR / "outputs" / "synthetic" / "models" / "native5_gold_only_model.joblib"))
    parser.add_argument("--out-dir", default=str(ROOT_DIR / "outputs" / "synthetic" / "silver"))
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_u = load_unlabeled_logging_dedup(args.unlabeled_csv)
    X_u, feat_names = build_features(df_u)
    X_u_np = X_u[feat_names].to_numpy(dtype=np.float32)

    summary_all = {"n_rows": int(len(df_u)), "n_holes": int(df_u["hole_id"].nunique())}
    for schema, mpath in [("native3", Path(args.gold_model_n3)), ("native5", Path(args.gold_model_n5))]:
        if not mpath.exists():
            continue
        bnd = joblib.load(mpath)
        probs = bnd["model"].predict_proba(X_u_np).astype(np.float32)
        s_int, s_w, s_tier, s_sum = generate_silver_from_teacher(
            df_u_dedup=df_u,
            teacher_probs=probs,
            log_init=bnd["viterbi"]["log_init"],
            log_trans=bnd["viterbi"]["log_trans"],
            schema=schema,
        )
        dord = bnd["domain_order"]
        df_u[f"silver_{schema}"] = pd.Series(s_int).map(dict(enumerate(dord))).values
        df_u[f"silver_weight_{schema}"] = s_w
        df_u[f"qaqc_tier_{schema}"] = s_tier
        summary_all[schema] = s_sum
        print(f"[{schema.upper()} Silver] usable={s_sum['usable_rows']:,}/{s_sum['n_rows']:,} | labels={s_sum['label_counts']}")

    with open(out_dir / "silver_qaqc_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_all, f, indent=2)
    print(f"Saved silver summary -> {out_dir / 'silver_qaqc_summary.json'} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
