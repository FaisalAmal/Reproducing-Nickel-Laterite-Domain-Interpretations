"""Six-Rule Deterministic Uncertainty Triage & Reason Attribution for Nickel Laterite Domaining.

Flags every predicted interval that the ML model could not resolve cleanly and explains
why it was flagged so resource geologists can perform risk-prioritized QA/QC review:
  1. MISSING_CORE_ASSAY         : Missing/invalid (-99) core chemistry (fe2o3, mgo, sio2, ni).
  2. VITERBI_OVERRULED_RAW      : Monotonic Viterbi overrode raw XGBoost (boulder/pocket/reversal).
  3. LOW_CONFIDENCE             : Chosen domain probability < low_conf_threshold (default 0.65).
  4. AMBIGUOUS_TRANSITION       : Near-tie between top-2 domains (margin < 0.20, transition zone).
  5. NON_LATERITIC_CHEM         : High-silica chert (SiO2>75%), aluminous clay cover
                                  (Al2O3>16%, MgO<4%, Ni<0.35%), or high-CaO (>8%).
  6. CHEM_INDEX_CONFLICT        : Final prediction conflicts with published UMIA/Mg-discontinuity
                                  benchmarks (bridged corestone or boundary anomaly).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from source_qaqc import compute_weathering_indices


def diagnose_unsolved_intervals(
    df: pd.DataFrame,
    probs: np.ndarray,
    pred_int: np.ndarray,
    domain_order: list[str],
    low_conf_threshold: float = 0.65,
    margin_threshold: float = 0.20,
) -> pd.DataFrame:
    """Return DataFrame with `unsolved_flag`, `unsolved_severity`, and `unsolved_reason` per row."""
    work = df if ("umia" in df.columns and "iol" in df.columns) else compute_weathering_indices(df)
    n = len(work)

    raw_int = np.argmax(probs, axis=1).astype(np.int8)
    chosen_p = probs[np.arange(n), pred_int]

    part_idx = np.argsort(probs, axis=1)
    top1_idx = part_idx[:, -1]
    top2_idx = part_idx[:, -2]
    top1_p = probs[np.arange(n), top1_idx]
    top2_p = probs[np.arange(n), top2_idx]
    margin = top1_p - top2_p

    fe2o3 = work["fe2o3"].to_numpy(dtype=np.float64)
    mgo = work["mgo"].to_numpy(dtype=np.float64)
    sio2 = work["sio2"].to_numpy(dtype=np.float64)
    ni = work["ni"].to_numpy(dtype=np.float64)
    al2o3 = work["al2o3"].to_numpy(dtype=np.float64) if "al2o3" in work.columns else np.full(n, np.nan)
    cao = work["cao"].to_numpy(dtype=np.float64) if "cao" in work.columns else np.full(n, np.nan)
    umia = work["umia"].to_numpy(dtype=np.float64)

    flags = np.zeros(n, dtype=bool)
    sev_num = np.zeros(n, dtype=np.int8)  # 0=OK, 1=REVIEW, 2=CRITICAL
    reasons: list[str] = [""] * n

    for i in range(n):
        r_list: list[str] = []
        s_i = 0

        pred_dom = domain_order[int(pred_int[i])]
        raw_dom = domain_order[int(raw_int[i])]
        p_ch = float(chosen_p[i])

        # 1. Missing core assays
        miss = []
        if np.isnan(fe2o3[i]):
            miss.append("Fe2O3")
        if np.isnan(mgo[i]):
            miss.append("MgO")
        if np.isnan(sio2[i]):
            miss.append("SiO2")
        if np.isnan(ni[i]):
            miss.append("Ni")
        if miss:
            r_list.append(f"MISSING_CORE_ASSAY({'+'.join(miss)})")
            s_i = max(s_i, 2 if len(miss) >= 2 else 1)

        # 2. Viterbi overruled raw XGBoost
        if raw_int[i] != pred_int[i]:
            r_list.append(f"VITERBI_OVERRULED_RAW(raw={raw_dom}->vit={pred_dom},p_vit={p_ch:.2f})")
            s_i = max(s_i, 2 if p_ch < 0.30 else 1)

        # 3. Low model confidence
        if p_ch < low_conf_threshold:
            r_list.append(f"LOW_CONFIDENCE(p_{pred_dom}={p_ch:.2f})")
            s_i = max(s_i, 2 if p_ch < 0.45 else 1)

        # 4. Ambiguous near-tie margin between top-2 domains
        if margin[i] < margin_threshold:
            d1 = domain_order[int(top1_idx[i])]
            d2 = domain_order[int(top2_idx[i])]
            r_list.append(f"AMBIGUOUS_TRANSITION({d1}={top1_p[i]:.2f}_vs_{d2}={top2_p[i]:.2f})")
            s_i = max(s_i, 1)

        # 5. Non-lateritic / out-of-distribution chemistry
        if not np.isnan(sio2[i]) and sio2[i] > 75.0:
            r_list.append(f"HIGH_SILICA_VEIN_OR_CHERT(SiO2={sio2[i]:.1f}%)")
            s_i = max(s_i, 1)
        if (
            (not np.isnan(al2o3[i]) and al2o3[i] > 16.0)
            and (not np.isnan(mgo[i]) and mgo[i] < 4.0)
            and (np.isnan(ni[i]) or ni[i] < 0.35)
        ):
            ni_txt = "NaN" if np.isnan(ni[i]) else f"{ni[i]:.2f}%"
            r_list.append(f"NON_LATERITIC_AL_CLAY_COVER(Al2O3={al2o3[i]:.1f}%,MgO={mgo[i]:.1f}%,Ni={ni_txt})")
            s_i = max(s_i, 2 if p_ch < 0.70 else 1)
        if not np.isnan(cao[i]) and cao[i] > 8.0:
            r_list.append(f"HIGH_CAO_NON_ULTRAMAFIC(CaO={cao[i]:.1f}%)")
            s_i = max(s_i, 1)

        # 6. Geochemical UMIA / Mg-discontinuity conflict
        u = umia[i]
        mg = mgo[i]
        fe = fe2o3[i]
        nv = ni[i]
        if not np.isnan(u) and not np.isnan(mg):
            if pred_dom in ("OVB", "LIM") and u < 15.0 and mg > 10.0:
                r_list.append(f"CHEM_INDEX_CONFLICT(UMIA={u:.1f},MgO={mg:.1f}%_in_{pred_dom})")
                s_i = max(s_i, 2 if p_ch < 0.70 else 1)
            elif pred_dom == "BRK" and ((u > 20.0 and mg < 18.0) or (not np.isnan(nv) and nv > 1.0 and u > 8.0)):
                r_list.append(f"CHEM_INDEX_CONFLICT(UMIA={u:.1f},Ni={nv:.2f}%_in_BRK)")
                s_i = max(s_i, 2 if p_ch < 0.70 else 1)
            elif pred_dom == "SAP" and u > 60.0 and mg < 2.5 and (not np.isnan(fe) and fe > 45.0):
                r_list.append(f"CHEM_INDEX_CONFLICT(LIM_POCKET:UMIA={u:.1f},Fe2O3={fe:.1f}%_in_SAP)")
                s_i = max(s_i, 1)
            elif pred_dom == "SAP" and u < 4.5 and mg > 35.0 and (not np.isnan(nv) and nv < 0.35):
                r_list.append(f"CHEM_INDEX_CONFLICT(CORESTONE_OR_BRK:UMIA={u:.1f},MgO={mg:.1f}%_in_SAP)")
                s_i = max(s_i, 1)

        if r_list:
            flags[i] = True
            sev_num[i] = s_i
            reasons[i] = " | ".join(r_list)

    sev_map = {0: "OK", 1: "REVIEW", 2: "CRITICAL"}
    sev_str = [sev_map[int(s)] for s in sev_num]

    return pd.DataFrame({
        "unsolved_flag": flags,
        "unsolved_severity": sev_str,
        "unsolved_reason": reasons,
    }, index=df.index)


def summarize_unsolved_flags(diag_df: pd.DataFrame) -> dict:
    """Summarize unsolved flag rates and top root causes for reporting."""
    n = len(diag_df)
    flagged = diag_df["unsolved_flag"]
    sev_counts = diag_df["unsolved_severity"].value_counts().to_dict()

    tag_counts: dict[str, int] = {}
    for r in diag_df.loc[flagged, "unsolved_reason"]:
        for part in str(r).split(" | "):
            tag = part.split("(")[0].strip()
            if tag:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
    top_tags = dict(sorted(tag_counts.items(), key=lambda x: x[1], reverse=True))

    return {
        "total_intervals": int(n),
        "n_unsolved": int(flagged.sum()),
        "pct_unsolved": round(float(flagged.mean() * 100.0), 2),
        "n_critical": int(sev_counts.get("CRITICAL", 0)),
        "n_review": int(sev_counts.get("REVIEW", 0)),
        "reason_counts": top_tags,
    }


def compute_triage_enrichment(
    df: pd.DataFrame,
    probs: np.ndarray,
    pred_int: np.ndarray,
    y_true: np.ndarray,
    domain_order: list[str],
) -> dict:
    """Compute exact uncertainty triage error-rate enrichment & error capture metrics."""
    diag = diagnose_unsolved_intervals(df, probs, pred_int, domain_order)
    summary = summarize_unsolved_flags(diag)
    flagged = diag["unsolved_flag"].to_numpy(dtype=bool)
    err = pred_int != y_true
    n_tot = len(y_true)
    n_err_tot = int(err.sum())
    n_flag = int(flagged.sum())
    n_sol = n_tot - n_flag

    sol_err_rate = float(err[~flagged].mean()) if n_sol > 0 else 0.0
    unsol_err_rate = float(err[flagged].mean()) if n_flag > 0 else 0.0
    err_captured_pct = float(err[flagged].sum() / max(n_err_tot, 1) * 100.0)
    enrichment_ratio = (
        round(float(unsol_err_rate / sol_err_rate), 2)
        if sol_err_rate > 0.0
        else None
    )

    return {
        **summary,
        "n_solved": int(n_sol),
        "pct_solved": round(float(n_sol / max(n_tot, 1) * 100.0), 2),
        "solved_accuracy_pct": round((1.0 - sol_err_rate) * 100.0, 2),
        "unsolved_accuracy_pct": round((1.0 - unsol_err_rate) * 100.0, 2),
        "solved_error_rate_pct": round(sol_err_rate * 100.0, 2),
        "unsolved_error_rate_pct": round(unsol_err_rate * 100.0, 2),
        "error_rate_enrichment_x": enrichment_ratio,
        "total_errors": n_err_tot,
        "errors_captured_in_flagged": int(err[flagged].sum()),
        "pct_total_errors_captured": round(err_captured_pct, 2),
    }


def evaluate_triage_capture_curves(
    df: pd.DataFrame,
    probs: np.ndarray,
    pred_int: np.ndarray,
    y_true: np.ndarray,
    domain_order: list[str],
    budgets: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.30),
    low_conf_threshold: float = 0.65,
    margin_threshold: float = 0.20,
) -> dict:
    """Compare 6-rule deterministic triage against pure confidence (`1 - max(p)`) and margin ranking.

    Also computes a rule-family ablation separating probabilistic rules (`LOW_CONFIDENCE`,
    `AMBIGUOUS_TRANSITION`) from geochemical/sequence rules (`MISSING_CORE_ASSAY`,
    `VITERBI_OVERRULED_RAW`, non-lateritic chemistry, and `CHEM_INDEX_CONFLICT`).
    """
    diag = diagnose_unsolved_intervals(
        df, probs, pred_int, domain_order,
        low_conf_threshold=low_conf_threshold, margin_threshold=margin_threshold,
    )
    flagged_6 = diag["unsolved_flag"].to_numpy(dtype=bool)
    err = (pred_int != y_true).astype(bool)
    n_tot = len(y_true)
    n_err = int(err.sum())

    def _stats_for_mask(mask: np.ndarray) -> dict:
        nf = int(mask.sum())
        ns = n_tot - nf
        ec = int(err[mask].sum())
        e_flag = float(ec / max(nf, 1))
        e_sol = float(err[~mask].sum() / max(ns, 1)) if ns > 0 else 0.0
        return {
            "budget_pct": round(100.0 * nf / max(n_tot, 1), 2),
            "n_flagged": nf,
            "errors_captured": ec,
            "error_capture_pct": round(100.0 * ec / max(n_err, 1), 2),
            "flagged_error_rate_pct": round(100.0 * e_flag, 2),
            "unflagged_error_rate_pct": round(100.0 * e_sol, 2),
            "enrichment_x": round(e_flag / e_sol, 2) if e_sol > 0.0 else None,
        }

    # Pure uncertainty score rankings (deterministic tie-breaking: stable mergesort by index)
    part = np.sort(probs, axis=1)
    u_conf = 1.0 - part[:, -1]
    u_margin = 1.0 - (part[:, -1] - part[:, -2])
    exact_budget = float(flagged_6.mean())
    has_holes = "hole_id" in df.columns
    hole_ids = df["hole_id"].to_numpy() if has_holes else None

    curves = {}
    for name, score in (("pure_confidence_1_minus_maxp", u_conf), ("pure_margin_1_minus_gap", u_margin)):
        order = np.argsort(-score, kind="mergesort")
        err_ord = err[order].astype(np.float64)
        cum_cap = np.cumsum(err_ord) / max(n_err, 1)
        x_frac = np.arange(1, n_tot + 1, dtype=np.float64) / max(n_tot, 1)
        auecc = float(np.trapezoid(cum_cap, x_frac)) if hasattr(np, "trapezoid") else float(np.trapz(cum_cap, x_frac))

        at_budgets = {}
        for b in budgets:
            k = max(1, min(n_tot, int(round(b * n_tot))))
            m = np.zeros(n_tot, dtype=bool)
            m[order[:k]] = True
            at_budgets[f"{int(round(b * 100))}pct"] = _stats_for_mask(m)

        k_match = max(0, min(n_tot, int(flagged_6.sum())))
        m_match = np.zeros(n_tot, dtype=bool)
        if k_match > 0:
            m_match[order[:k_match]] = True

        # Exact 2x2 error Venn decomposition against the matched-budget ranked queue P
        venn_2x2 = {
            "E_and_R_and_P": int((err & flagged_6 & m_match).sum()),
            "E_and_R_and_notP": int((err & flagged_6 & (~m_match)).sum()),
            "E_and_notR_and_P": int((err & (~flagged_6) & m_match).sum()),
            "E_and_notR_and_notP": int((err & (~flagged_6) & (~m_match)).sum()),
        }
        entry = {
            "AUECC_0_100pct": round(auecc, 4),
            "capture_auc": round(auecc, 4),  # alias kept for backward compatibility
            "tie_breaking_rule": "stable mergesort descending by score; ties broken by sorted row index",
            "at_exact_matched_budget": _stats_for_mask(m_match),
            "matched_budget_error_venn_2x2": venn_2x2,
            "at_budgets": at_budgets,
        }
        if has_holes:
            h_r = set(hole_ids[flagged_6])
            h_p = set(hole_ids[m_match])
            entry["distinct_holes_referred"] = {
                "holes_in_R": len(h_r),
                "holes_in_P": len(h_p),
                "holes_in_both": len(h_r & h_p),
            }
        curves[name] = entry

    # Fixed-threshold rule-family ablation (distinct from matched-budget ranking Venn above)
    prob_tags = ("LOW_CONFIDENCE", "AMBIGUOUS_TRANSITION")
    geo_tags = (
        "MISSING_CORE_ASSAY",
        "VITERBI_OVERRULED_RAW",
        "HIGH_SILICA_VEIN_OR_CHERT",
        "NON_LATERITIC_AL_CLAY_COVER",
        "HIGH_CAO_NON_ULTRAMAFIC",
        "CHEM_INDEX_CONFLICT",
    )
    reasons_s = diag["unsolved_reason"].astype(str)
    prob_mask = reasons_s.apply(lambda s: any(t in s for t in prob_tags)).to_numpy(dtype=bool)
    geo_mask = reasons_s.apply(lambda s: any(t in s for t in geo_tags)).to_numpy(dtype=bool)
    fixed_geo_excl_mask = geo_mask & (~prob_mask)

    return {
        "n_intervals": int(n_tot),
        "n_errors": n_err,
        "exact_matched_budget_pct": round(100.0 * exact_budget, 2),
        "six_rule_triage": _stats_for_mask(flagged_6),
        "baselines": curves,
        "fixed_prob_rule_exclusive": {
            "definition": "Errors caught by geochem/seq rules outside the two fixed probability rules (p<0.65 or margin<0.20); distinct from matched-budget ranking Venn.",
            "n_flagged": int(fixed_geo_excl_mask.sum()),
            "n_errors": int(err[fixed_geo_excl_mask].sum()),
        },
        "rule_family_ablation": {
            "probabilistic_rules_only": _stats_for_mask(prob_mask),
            "geochem_seq_rules_only": _stats_for_mask(geo_mask),
            "fixed_prob_rule_exclusive_errors": int(err[fixed_geo_excl_mask].sum()),
            "fixed_prob_rule_exclusive_flagged": int(fixed_geo_excl_mask.sum()),
        },
    }


def paired_triage_hole_bootstrap(
    hole_ids: np.ndarray,
    y_true: np.ndarray,
    pred_int: np.ndarray,
    mask_r: np.ndarray,
    mask_p: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Paired drillhole-clustered bootstrap comparing two fixed triage queues `mask_r` minus `mask_p`.

    Resamples drillholes with replacement while holding each interval's queue membership fixed,
    returning recall and precision differences (in percentage points), 95% percentile CIs, and
    continuity-corrected two-sided bootstrap p-values (`2 * (min(n_le, n_ge) + 1) / (B + 1)`).
    """
    err = (np.asarray(pred_int) != np.asarray(y_true)).astype(bool)
    r_m = np.asarray(mask_r, dtype=bool)
    p_m = np.asarray(mask_p, dtype=bool)
    _, inv = np.unique(np.asarray(hole_ids), return_inverse=True)
    n_h = int(inv.max()) + 1 if len(inv) else 0
    if n_h == 0:
        raise ValueError("hole_ids must be non-empty")

    e_h = np.bincount(inv, weights=err.astype(np.float64), minlength=n_h)
    r_h = np.bincount(inv, weights=r_m.astype(np.float64), minlength=n_h)
    p_h = np.bincount(inv, weights=p_m.astype(np.float64), minlength=n_h)
    er_h = np.bincount(inv, weights=(err & r_m).astype(np.float64), minlength=n_h)
    ep_h = np.bincount(inv, weights=(err & p_m).astype(np.float64), minlength=n_h)

    pt_rec_r = float(er_h.sum() / max(e_h.sum(), 1.0))
    pt_rec_p = float(ep_h.sum() / max(e_h.sum(), 1.0))
    pt_pre_r = float(er_h.sum() / max(r_h.sum(), 1.0))
    pt_pre_p = float(ep_h.sum() / max(p_h.sum(), 1.0))

    d_rec = np.empty(n_boot, dtype=np.float64)
    d_pre = np.empty(n_boot, dtype=np.float64)
    rng = np.random.default_rng(seed)
    chunk = 250
    pos = 0
    while pos < n_boot:
        b = min(chunk, n_boot - pos)
        idx = rng.integers(0, n_h, size=(b, n_h))
        w = np.empty((b, n_h), dtype=np.float64)
        for row_i in range(b):
            w[row_i] = np.bincount(idx[row_i], minlength=n_h)
        eb = np.maximum(w @ e_h, 1e-12)
        rb = np.maximum(w @ r_h, 1e-12)
        pb = np.maximum(w @ p_h, 1e-12)
        erb = w @ er_h
        epb = w @ ep_h
        d_rec[pos : pos + b] = (erb - epb) / eb
        d_pre[pos : pos + b] = (erb / rb) - (epb / pb)
        pos += b

    def _p2(d: np.ndarray) -> float:
        p = 2.0 * (min(int(np.sum(d <= 0.0)), int(np.sum(d >= 0.0))) + 1.0) / (n_boot + 1.0)
        return float(min(p, 1.0))

    return {
        "n_holes": n_h,
        "n_boot": int(n_boot),
        "recall_R_pct": round(pt_rec_r * 100.0, 2),
        "recall_P_pct": round(pt_rec_p * 100.0, 2),
        "delta_recall_R_minus_P_pp": round((pt_rec_r - pt_rec_p) * 100.0, 2),
        "delta_recall_ci95_pp": [round(float(np.percentile(d_rec, 2.5)) * 100.0, 2), round(float(np.percentile(d_rec, 97.5)) * 100.0, 2)],
        "delta_recall_p": round(_p2(d_rec), 5),
        "precision_R_pct": round(pt_pre_r * 100.0, 2),
        "precision_P_pct": round(pt_pre_p * 100.0, 2),
        "delta_precision_R_minus_P_pp": round((pt_pre_r - pt_pre_p) * 100.0, 2),
        "delta_precision_ci95_pp": [round(float(np.percentile(d_pre, 2.5)) * 100.0, 2), round(float(np.percentile(d_pre, 97.5)) * 100.0, 2)],
        "delta_precision_p": round(_p2(d_pre), 5),
    }
