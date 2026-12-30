"""4-Tier Source Domain QA/QC Engine for Nickel Laterite Drillhole Assays.

Separates true human manual-logging/domaining errors from valid geological generalization
(enclosed unweathered corestones/boulders and internal fine-fraction Fe pockets) BEFORE
ML training, anchored on published weathering indices:
  - Molar UMIA (Aiglsperger et al., 2016)
  - wt.% IOL using total iron as Fe2O3(T) (Babechuk et al., 2014; adapted from Schellmann, 1986) as missing-MgO fallback
  - Mg-Discontinuity & Ultramafic Protore Ni Baseline (Butt & Cluzel, 2013; Marsh et al., 2013)

QA/QC Tiers:
  - Tier 0 (CLEAN)            : Geochemically consistent -> keep in ML training (weight=1.0).
  - Tier 1 (VALID_COMPLEXITY) : Local UMIA/IOL anomaly strictly enclosed inside valid host domain
                                (<=3.0 m corestone/Fe pocket -> weight=1.0) or short <=3.0 m low
                                Core_Rec (<0.70 -> weight=low_rec_weight, default 0.5) so the model
                                learns valid geologist boulder bridging without giving full weight
                                to physically unreliable low-recovery zones.
  - Tier 2 (BOUNDARY_REVIEW)  : Mild <=1.0 m contact subjectivity -> keep (weight=0.5), flag for review.
  - Tier 3 (HUMAN_ERROR)      : Unenclosed gross coding mistake, impossible UMIA/IOL/MgO chemistry,
                                sustained >3.0 m anomaly, or high-confidence fold-nested OOF error
                                -> QUARANTINE from ML training (weight=0.0) & export for audit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Exact oxide molar masses (g/mol) for Aiglsperger et al. (2016) molar UMIA
M_AL2O3 = 101.961
M_FE2O3 = 159.688
M_SIO2 = 60.084
M_MGO = 40.304


def compute_weathering_indices(df: pd.DataFrame) -> pd.DataFrame:
    """Compute molar UMIA (Aiglsperger et al., 2016) and wt.% IOL with Fe2O3(T) (Babechuk et al., 2014).

    Missing-oxide behavior:
      - Missing `al2o3` is filled with 0.0 so UMIA reduces conservatively to molar
        Fe2O3 / (SiO2 + MgO + Fe2O3) and IOL reduces to Fe2O3 / (SiO2 + Fe2O3).
      - When `mgo` is missing (NaN), UMIA is NaN and Pass-1 guardrails fall back explicitly
        to wt.% IOL (OVB/LIM: IOL < 45 & SiO2 > 30; BRK: IOL > 70 & Fe2O3 > 35).
    """
    al = df["al2o3"].fillna(0.0).to_numpy(dtype=np.float64) if "al2o3" in df.columns else np.zeros(len(df))
    fe = df["fe2o3"].to_numpy(dtype=np.float64)
    si = df["sio2"].to_numpy(dtype=np.float64)
    mg = df["mgo"].to_numpy(dtype=np.float64)

    n_al = al / M_AL2O3
    n_fe = fe / M_FE2O3
    n_si = si / M_SIO2
    n_mg = mg / M_MGO

    denom_umia = n_si + n_mg + n_al + n_fe
    with np.errstate(divide="ignore", invalid="ignore"):
        umia = np.where(
            (denom_umia > 0.0) & (~np.isnan(fe)) & (~np.isnan(si)) & (~np.isnan(mg)),
            100.0 * (n_al + n_fe) / denom_umia,
            np.nan,
        )
        denom_iol = si + al + fe
        iol = np.where(
            (denom_iol > 0.0) & (~np.isnan(fe)) & (~np.isnan(si)),
            100.0 * (al + fe) / denom_iol,
            np.nan,
        )

    out = df.copy()
    out["umia"] = umia.astype(np.float32)
    out["iol"] = iol.astype(np.float32)
    return out


def _detect_raw_guardrail_flags(
    df: pd.DataFrame,
    domain_col: str,
    domain_order: list[str],
    strictness_shift: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate published UMIA / IOL / Mg-discontinuity guardrails per interval.

    Rule Precedence (First-Match Semantics):
      Chemical rules (1-6) are evaluated before the backward-reversal check (rule 7),
      and the first matching rule populates `rule_code`. In `run_source_qaqc`, enclosure
      tests whether any unflagged same-domain interval exists above and below the run,
      and low-recovery protection evaluates the run-mean `core_rec < 0.70`. On the
      monotonic Gold industrial portfolios (0 pre-existing reversals), chemical-vs-reversal
      precedence never alters any training weight; on synthetic or non-monotonic inputs
      that trigger a chemical flag on a reversed interval, chemical precedence applies.

    Parameters
    ----------
    strictness_shift : float, default 0.0
        Sensitivity perturbation on UMIA/IOL/MgO thresholds:
          - `0.0`  : baseline published guardrails.
          - `+0.10`: 10% stricter (upper `<` cutoffs * 1.10; lower `>` cutoffs * 0.90).
          - `-0.10`: 10% looser   (upper `<` cutoffs * 0.90; lower `>` cutoffs * 1.10).
    """
    n = len(df)
    dom = df[domain_col].astype(str).str.strip().str.upper().to_numpy()
    umia = df["umia"].to_numpy(dtype=np.float64)
    iol = df["iol"].to_numpy(dtype=np.float64)
    mg = df["mgo"].to_numpy(dtype=np.float64)
    fe = df["fe2o3"].to_numpy(dtype=np.float64)
    si = df["sio2"].to_numpy(dtype=np.float64)
    ni = df["ni"].to_numpy(dtype=np.float64)

    hi_m = 1.0 + float(strictness_shift)
    lo_m = 1.0 - float(strictness_shift)

    rule_code = np.full(n, "", dtype=object)
    severe = np.zeros(n, dtype=bool)
    suggested = np.full(n, "", dtype=object)

    def _apply(mask: np.ndarray, code: str, is_severe: bool, sug: str) -> None:
        take = mask & (rule_code == "")
        rule_code[take] = code
        severe[take] = is_severe
        suggested[take] = sug

    is_lim_or_ovb = np.isin(dom, ["OVB", "LIM"])
    is_sap = dom == "SAP"
    is_bsap = dom == "BSAP"
    is_brk = dom == "BRK"

    # 1. Severe / moderate OVB or LIM below Mg-discontinuity (Butt & Cluzel 2013; Aiglsperger 2016)
    _apply(
        is_lim_or_ovb & (umia < 10.0 * hi_m) & (mg > 15.0 * lo_m),
        "LIM_GROSS_BELOW_MG_DISCONT",
        True,
        "SAP",
    )
    _apply(
        is_lim_or_ovb
        & (
            ((umia < 15.0 * hi_m) & (mg > 10.0 * lo_m))
            | (np.isnan(mg) & (iol < 45.0 * hi_m) & (si > 30.0))
        ),
        "LIM_BELOW_MG_DISCONT",
        False,
        "SAP",
    )

    # 2. Bedrock with strongly lateritic UMIA/IOL (Aiglsperger 2016: BRK ~3, never >25-35)
    _apply(
        is_brk & ((umia > 35.0 * lo_m) | (np.isnan(mg) & (iol > 70.0 * lo_m) & (fe > 35.0))),
        "BRK_GROSS_LATERITIC",
        True,
        "LIM",
    )
    _apply(
        is_brk & ((umia > 20.0 * lo_m) & (mg < 18.0 * hi_m)),
        "BRK_WEATHERED_SAP_OR_LIM",
        True,
        "SAP",
    )

    # 3. Bedrock with high ore-grade Ni + weathered UMIA (Marsh et al. 2013: protore <=0.3-0.4% Ni)
    _apply(
        is_brk & (ni > 1.2) & (umia > 8.0 * lo_m),
        "BRK_GROSS_ORE_GRADE_SAP",
        True,
        "SAP",
    )
    _apply(
        is_brk & (ni > 1.0) & (mg < 26.0 * hi_m),
        "BRK_ORE_GRADE_SAP",
        False,
        "SAP",
    )

    # 4. Saprolite with pure ferruginous limonite chemistry (internal Fe pocket OR boundary drag)
    _apply(
        is_sap & (umia > 60.0 * lo_m) & (mg < 2.5 * hi_m) & (fe > 45.0),
        "SAP_STRONG_LIMONITE_CHEM",
        False,
        "LIM",
    )

    # 5. Saprolite with fresh unweathered peridotite chemistry (enclosed corestone OR BRK drag)
    _apply(
        is_sap & (umia < 4.5 * hi_m) & (mg > 35.0 * lo_m) & (ni < 0.35) & (fe < 12.0),
        "SAP_FRESH_PERIDOTITE_CHEM",
        False,
        "BRK" if "BSAP" not in domain_order else "BSAP",
    )

    # 6. Native 5-domain BSAP (basal / rocky saprolite) with high-grade ore Ni or strongly lateritic chemistry
    if "BSAP" in domain_order:
        _apply(
            is_bsap & (ni > 1.5) & (umia > 5.0 * lo_m),
            "BSAP_GROSS_HIGH_GRADE_ORE",
            False,
            "SAP",
        )
        _apply(
            is_bsap & (umia > 35.0 * lo_m) & (mg < 8.0 * hi_m),
            "BSAP_GROSS_LATERITIC",
            True,
            "LIM",
        )

    # 7. Non-monotonic manual logging reversals
    dmap = {d: i for i, d in enumerate(domain_order)}
    d_int = np.array([dmap.get(x, -1) for x in dom], dtype=np.int16)
    hole_ids = df["hole_id"].to_numpy()
    same_hole = np.zeros(n, dtype=bool)
    same_hole[1:] = hole_ids[1:] == hole_ids[:-1]
    rev_mask = same_hole & (d_int >= 0) & (np.roll(d_int, 1) >= 0) & (d_int < np.roll(d_int, 1))
    _apply(rev_mask, "NON_MONOTONIC_REVERSAL", True, "CHECK_ORDER")

    return rule_code, severe, suggested


def run_source_qaqc(
    df: pd.DataFrame,
    domain_col: str,
    domain_order: list[str],
    max_corestone_thickness_m: float = 3.0,
    max_boundary_subjectivity_m: float = 1.0,
    low_recovery_threshold: float = 0.70,
    low_rec_weight: float = 0.5,
    strictness_shift: float = 0.0,
    oof_probs: np.ndarray | None = None,
    oof_error_min_thickness_m: float = 2.0,
) -> pd.DataFrame:
    """Run 4-tier source QA/QC separating valid boulders/pockets from true human errors."""
    out = compute_weathering_indices(df)
    n = len(out)
    hole_ids = out["hole_id"].to_numpy()
    dom = out[domain_col].astype(str).str.strip().str.upper().to_numpy()
    d_from = out["depth_from"].to_numpy(dtype=np.float64)
    d_to = out["depth_to"].to_numpy(dtype=np.float64)
    thickness = np.maximum(d_to - d_from, 0.0)

    has_rec = "core_rec" in out.columns
    core_rec = pd.to_numeric(out["core_rec"], errors="coerce").to_numpy(dtype=np.float64) if has_rec else np.full(n, np.nan)

    rule_code, severe, suggested = _detect_raw_guardrail_flags(
        out, domain_col, domain_order, strictness_shift=strictness_shift
    )
    flagged = rule_code != ""

    tier = np.full(n, "CLEAN", dtype=object)
    qaqc_reason = np.full(n, "", dtype=object)
    sample_weight = np.ones(n, dtype=np.float32)

    change = np.flatnonzero(hole_ids[1:] != hole_ids[:-1]) + 1
    h_starts = np.concatenate(([0], change))
    h_ends = np.concatenate((change, [n]))

    for hs, he in zip(h_starts, h_ends):
        h_flag = flagged[hs:he]
        if not h_flag.any():
            continue

        h_dom = dom[hs:he]
        h_code = rule_code[hs:he]
        h_sev = severe[hs:he]
        h_thk = thickness[hs:he]
        h_rec = core_rec[hs:he]
        L = he - hs

        i = 0
        while i < L:
            if not h_flag[i]:
                i += 1
                continue
            j = i + 1
            while j < L and h_flag[j] and h_dom[j] == h_dom[i]:
                j += 1

            run_dom = h_dom[i]
            run_thk = float(h_thk[i:j].sum())
            run_has_severe = bool(h_sev[i:j].any())
            primary_code = sorted(set(h_code[i:j].tolist()))[0]

            valid_same_above = any((h_dom[k] == run_dom) and (not h_flag[k]) for k in range(0, i))
            valid_same_below = any((h_dom[k] == run_dom) and (not h_flag[k]) for k in range(j, L))
            is_enclosed = valid_same_above and valid_same_below

            rec_vals = h_rec[i:j]
            low_rec = bool(np.isfinite(rec_vals).any() and np.nanmean(rec_vals) < low_recovery_threshold)

            touches_upper_contact = (i > 0) and (h_dom[i - 1] != run_dom)
            touches_lower_contact = (j < L) and (h_dom[j] != run_dom)
            touches_eoh_or_collar = (i == 0) or (j == L)

            g_s, g_e = hs + i, hs + j

            if is_enclosed and (run_thk <= max_corestone_thickness_m) and (primary_code != "NON_MONOTONIC_REVERSAL"):
                tier[g_s:g_e] = "VALID_COMPLEXITY"
                qaqc_reason[g_s:g_e] = f"ENCLOSED_CORESTONE_OR_POCKET:{primary_code}({run_thk:.1f}m)"
                sample_weight[g_s:g_e] = 1.0
            elif low_rec and (run_thk <= max_corestone_thickness_m) and (primary_code != "NON_MONOTONIC_REVERSAL"):
                tier[g_s:g_e] = "VALID_COMPLEXITY"
                qaqc_reason[g_s:g_e] = f"LOW_CORE_REC_COMPLEXITY:{primary_code}({run_thk:.1f}m)"
                sample_weight[g_s:g_e] = float(low_rec_weight)
            elif (not run_has_severe) and (touches_upper_contact or touches_lower_contact) and (run_thk <= max_boundary_subjectivity_m):
                tier[g_s:g_e] = "BOUNDARY_REVIEW"
                qaqc_reason[g_s:g_e] = f"CONTACT_SUBJECTIVITY:{primary_code}({run_thk:.1f}m)"
                sample_weight[g_s:g_e] = 0.5
            else:
                ctx = (
                    "UNENCLOSED_CONTACT_DRAG"
                    if (touches_upper_contact or touches_lower_contact)
                    else ("COLLAR_OR_EOH_MISCODE" if touches_eoh_or_collar else "SUSTAINED_INTERNAL_MISCODE")
                )
                tier[g_s:g_e] = "HUMAN_ERROR"
                qaqc_reason[g_s:g_e] = f"{ctx}:{primary_code}({run_thk:.1f}m)"
                sample_weight[g_s:g_e] = 0.0

            i = j

    # Optional Stage-2: Fold-Nested OOF Consensus Check (never overrides Pass-1 VALID_COMPLEXITY)
    if oof_probs is not None:
        dmap = {d: i for i, d in enumerate(domain_order)}
        y_idx = np.array([dmap.get(x, -1) for x in dom], dtype=np.int16)
        valid_y = y_idx >= 0
        p_manual = np.where(valid_y, oof_probs[np.arange(n), np.maximum(y_idx, 0)], 1.0)
        p_best_idx = np.argmax(oof_probs, axis=1)
        p_best = oof_probs[np.arange(n), p_best_idx]

        oof_suspect = (
            valid_y
            & (tier == "CLEAN")
            & (p_best_idx != y_idx)
            & (p_manual < 0.04)
            & (p_best > 0.92)
        )

        for hs, he in zip(h_starts, h_ends):
            hsus = oof_suspect[hs:he]
            if not hsus.any():
                continue
            h_dom = dom[hs:he]
            h_thk = thickness[hs:he]
            h_pbest = p_best_idx[hs:he]
            L = he - hs
            i = 0
            while i < L:
                if not hsus[i]:
                    i += 1
                    continue
                j = i + 1
                while j < L and hsus[j] and h_dom[j] == h_dom[i] and h_pbest[j] == h_pbest[i]:
                    j += 1
                run_thk = float(h_thk[i:j].sum())
                run_dom = h_dom[i]
                sug_dom = domain_order[int(h_pbest[i])]

                clean_same_above = any((h_dom[k] == run_dom) and (not hsus[k]) for k in range(0, i))
                clean_same_below = any((h_dom[k] == run_dom) and (not hsus[k]) for k in range(j, L))
                is_enclosed = clean_same_above and clean_same_below

                g_s, g_e = hs + i, hs + j
                if (not is_enclosed) and (run_thk >= oof_error_min_thickness_m):
                    tier[g_s:g_e] = "HUMAN_ERROR"
                    qaqc_reason[g_s:g_e] = f"OOF_CONSENSUS_DRAG:{run_dom}->{sug_dom}({run_thk:.1f}m)"
                    suggested[g_s:g_e] = sug_dom
                    sample_weight[g_s:g_e] = 0.0
                elif (not is_enclosed) and (run_thk > 0.0):
                    tier[g_s:g_e] = "BOUNDARY_REVIEW"
                    qaqc_reason[g_s:g_e] = f"OOF_BOUNDARY_SHIFT:{run_dom}->{sug_dom}({run_thk:.1f}m)"
                    suggested[g_s:g_e] = sug_dom
                    sample_weight[g_s:g_e] = 0.5
                i = j

    out["qaqc_tier"] = tier
    out["qaqc_reason"] = qaqc_reason
    out["qaqc_suggested"] = suggested
    out["qaqc_weight"] = sample_weight
    return out


def summarize_qaqc(qaqc_df: pd.DataFrame, domain_col: str) -> dict:
    """Return structured summary of QA/QC tier counts, meters, and top error causes."""
    lens = (qaqc_df["depth_to"] - qaqc_df["depth_from"]).clip(lower=0.0)
    tot_rows = len(qaqc_df)
    tot_m = float(lens.sum())
    tiers = {}
    for t in ("CLEAN", "VALID_COMPLEXITY", "BOUNDARY_REVIEW", "HUMAN_ERROR"):
        m = qaqc_df["qaqc_tier"] == t
        tiers[t] = {
            "n_intervals": int(m.sum()),
            "pct_intervals": round(float(m.mean() * 100.0), 3),
            "n_holes": int(qaqc_df.loc[m, "hole_id"].nunique()),
            "total_m": round(float(lens[m].sum()), 2),
            "pct_m": round(float(lens[m].sum() / max(tot_m, 1e-9) * 100.0), 3),
        }

    err_df = qaqc_df[qaqc_df["qaqc_tier"] == "HUMAN_ERROR"]
    top_reasons = (
        err_df["qaqc_reason"]
        .str.replace(r"\([0-9.]+m\)", "", regex=True)
        .value_counts()
        .head(12)
        .to_dict()
    )
    by_dom = pd.crosstab(qaqc_df[domain_col], qaqc_df["qaqc_tier"]).to_dict()
    return {
        "total_intervals": tot_rows,
        "total_holes": int(qaqc_df["hole_id"].nunique()),
        "total_m": round(tot_m, 2),
        "tiers": tiers,
        "top_human_error_reasons": top_reasons,
        "by_domain": by_dom,
    }


def compute_clr_mahalanobis(
    df: pd.DataFrame,
    domain_col: str,
    oxide_cols: tuple[str, ...] = ("fe2o3", "mgo", "sio2", "al2o3", "ni", "co"),
    pseudocount: float = 1e-4,
    mad_clip: float = 4.5,
) -> pd.Series:
    """Compute compositional CLR/ILR Mahalanobis distance D_M per domain (Aitchison, 1986).

    Projects centered log-ratios (CLR) of complete `oxide_cols` rows onto the orthonormal
    Helmert ILR basis (rank D - 1, avoiding zero-sum covariance singularity) and computes
    exact Euclidean-equivalent Aitchison Mahalanobis distance using robust MAD-trimmed
    within-domain covariance matrices (df = D - 1).
    """
    cols = [c for c in oxide_cols if c in df.columns]
    if len(cols) < 2:
        raise ValueError(f"Need at least 2 oxide columns present in df; found {cols}")

    d_dim = len(cols)
    # Orthonormal Helmert contrast matrix V of shape (D, D - 1)
    v_helm = np.zeros((d_dim, d_dim - 1), dtype=np.float64)
    for j in range(d_dim - 1):
        k = j + 1
        v_helm[:k, j] = 1.0 / np.sqrt(k * (k + 1))
        v_helm[k, j] = -k / np.sqrt(k * (k + 1))

    dm = pd.Series(np.nan, index=df.index, dtype=np.float64, name="clr_mahalanobis_dm")
    complete = df[cols].notna().all(axis=1)
    dom_series = df[domain_col].astype(str).str.strip().str.upper()

    for dom in dom_series.dropna().unique():
        mask = complete & (dom_series == dom)
        idx = df.index[mask]
        if len(idx) < max(30, d_dim * 4):
            continue
        x_raw = df.loc[idx, cols].to_numpy(dtype=np.float64)
        x_pos = np.where(x_raw <= 0.0, float(pseudocount), x_raw)
        log_x = np.log(x_pos)
        clr = log_x - log_x.mean(axis=1, keepdims=True)
        ilr = clr @ v_helm

        med = np.median(ilr, axis=0)
        mad = np.median(np.abs(ilr - med), axis=0) * 1.4826
        mad = np.where(mad < 1e-4, np.std(ilr, axis=0) + 1e-4, mad)
        core = np.all(np.abs((ilr - med) / mad) < mad_clip, axis=1)
        x_core = ilr[core] if int(core.sum()) >= max(20, d_dim * 3) else ilr

        mu = x_core.mean(axis=0)
        cov = np.cov(x_core, rowvar=False) + np.eye(d_dim - 1) * 1e-6
        inv_cov = np.linalg.inv(cov)
        diff = ilr - mu
        dist2 = np.maximum(np.einsum("ij,jk,ik->i", diff, inv_cov, diff), 0.0)
        dm.loc[idx] = np.sqrt(dist2)

    return dm
