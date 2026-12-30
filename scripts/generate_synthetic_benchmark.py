"""Deterministic Synthetic Nickel Laterite Drillhole Benchmark Generator.

Generates five anonymized synthetic CSV datasets under `data/synthetic/` matching the
exact column schema of `src/preprocessing.py` and `src/silver_generalizer.py`:
  - `gold_n3.csv`     : 6 projects (P3A-P3F), 240 holes, Native 3 (LIM / SAP / BRK)
  - `gold_n5.csv`     : 6 projects (P5A-P5F), 300 holes, Native 5 (OVB / LIM / SAP / BSAP / BRK)
  - `portfolio_u.csv` : 4 projects (PU1-PU4), 200 holes, unlabeled raw lithology logging (no OVB)
  - `blind_a.csv`     : 1 unseen project (BA), 80 holes, Native 3 + non-lateritic Al-clay cover
  - `blind_b.csv`     : 1 unseen project (BB), 120 holes, Native 5 + ~30% non-BRK EOH + 50% missing Al2O3/Cr2O3/MnO

Injects all geological & QA/QC edge cases evaluated in the manuscript:
  - Enclosed <=3.0 m fresh-peridotite corestones & Fe-rich pockets (`VALID_COMPLEXITY`)
  - Pass-1 gross chemical typos & Pass-2 >=2.0 m boundary-drag errors (`HUMAN_ERROR`)
  - Low core-recovery intervals (`Core_Rec < 0.70`) and `-99` / `NaN` missing assay sentinels

Usage:
    python scripts/generate_synthetic_benchmark.py --out-dir data/synthetic --seed 42
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent


def _clip_pos(val: float, lo: float, hi: float) -> float:
    return float(np.clip(val, lo, hi))


def _sample_horizon_chem(
    rng: np.random.Generator,
    horizon: str,
    rel_pos_in_zone: float,
    proj_fe_shift: float = 0.0,
    proj_mg_shift: float = 0.0,
    proj_ni_shift: float = 0.0,
) -> dict[str, float]:
    """Generate geochemically coherent major/trace oxides for a 1 m composite interval."""
    p = float(np.clip(rel_pos_in_zone, 0.0, 1.0))

    if horizon == "OVB":
        fe2o3 = _clip_pos(rng.normal(42.0 + 4.0 * p + proj_fe_shift, 4.0), 26.0, 56.0)
        al2o3 = _clip_pos(rng.normal(12.5 - 2.5 * p, 2.0), 7.5, 19.0)
        mgo = _clip_pos(rng.normal(1.2 + 0.5 * p + proj_mg_shift, 0.5), 0.2, 3.8)
        sio2 = _clip_pos(rng.normal(18.0 - 3.0 * p, 3.5), 6.0, 32.0)
        ni = _clip_pos(rng.normal(0.55 + 0.25 * p + proj_ni_shift, 0.14), 0.18, 1.05)
        co = _clip_pos(rng.normal(0.06 + 0.02 * p, 0.02), 0.01, 0.16)
        cao = _clip_pos(rng.normal(0.18, 0.08), 0.02, 0.8)
        cr2o3 = _clip_pos(rng.normal(2.2, 0.5), 0.6, 4.5)
        mno = _clip_pos(rng.normal(0.45, 0.18), 0.08, 1.4)
    elif horizon == "LIM":
        fe2o3 = _clip_pos(rng.normal(59.0 - 7.0 * p + proj_fe_shift, 4.5), 40.0, 74.0)
        al2o3 = _clip_pos(rng.normal(6.5 - 1.5 * p, 1.4), 2.5, 11.5)
        mgo = _clip_pos(rng.normal(1.4 + 2.8 * (p ** 2) + proj_mg_shift, 0.9), 0.3, 6.8)
        sio2 = _clip_pos(rng.normal(9.5 + 7.5 * p, 3.2), 3.0, 26.0)
        ni = _clip_pos(rng.normal(1.05 + 0.32 * p + proj_ni_shift, 0.18), 0.55, 1.75)
        co = _clip_pos(rng.normal(0.12 + 0.04 * p, 0.03), 0.03, 0.28)
        cao = _clip_pos(rng.normal(0.12, 0.05), 0.02, 0.6)
        cr2o3 = _clip_pos(rng.normal(3.1, 0.6), 1.2, 5.5)
        mno = _clip_pos(rng.normal(0.95 + 0.3 * p, 0.28), 0.2, 2.4)
    elif horizon == "FSAP":
        # Transition ferruginous saprolite straddling the Mg-discontinuity
        fe2o3 = _clip_pos(rng.normal(37.0 - 8.0 * p + proj_fe_shift, 4.5), 22.0, 50.0)
        al2o3 = _clip_pos(rng.normal(4.0 - 0.8 * p, 1.0), 1.5, 7.5)
        mgo = _clip_pos(rng.normal(6.0 + 7.5 * p + proj_mg_shift, 2.2), 2.0, 18.0)
        sio2 = _clip_pos(rng.normal(28.0 + 6.0 * p, 3.5), 16.0, 40.0)
        ni = _clip_pos(rng.normal(1.45 + 0.35 * p + proj_ni_shift, 0.25), 0.80, 2.40)
        co = _clip_pos(rng.normal(0.09, 0.03), 0.02, 0.20)
        cao = _clip_pos(rng.normal(0.20, 0.08), 0.03, 0.9)
        cr2o3 = _clip_pos(rng.normal(1.9, 0.4), 0.7, 3.5)
        mno = _clip_pos(rng.normal(0.55, 0.18), 0.12, 1.4)
    elif horizon == "SAP":
        fe2o3 = _clip_pos(rng.normal(26.0 - 11.0 * p + proj_fe_shift, 3.8), 11.0, 39.0)
        al2o3 = _clip_pos(rng.normal(2.8 - 1.2 * p, 0.7), 0.7, 5.8)
        mgo = _clip_pos(rng.normal(15.0 + 13.0 * p + proj_mg_shift, 2.8), 6.5, 34.0)
        sio2 = _clip_pos(rng.normal(35.0 + 5.5 * p, 3.0), 25.0, 48.0)
        # Mineralized saprolite peaking in upper-mid saprolite and tapering near base
        ni_curve = 2.15 - 0.55 * (p ** 1.6)
        ni = _clip_pos(rng.normal(ni_curve + proj_ni_shift, 0.28), 0.95, 3.40)
        co = _clip_pos(rng.normal(0.055 - 0.02 * p, 0.015), 0.015, 0.14)
        cao = _clip_pos(rng.normal(0.28, 0.12), 0.04, 1.2)
        cr2o3 = _clip_pos(rng.normal(1.25 - 0.35 * p, 0.3), 0.4, 2.6)
        mno = _clip_pos(rng.normal(0.32 - 0.10 * p, 0.10), 0.08, 0.85)
    elif horizon in ("BSAP", "RSAP"):
        fe2o3 = _clip_pos(rng.normal(13.5 - 3.2 * p + proj_fe_shift, 1.8), 8.5, 20.0)
        al2o3 = _clip_pos(rng.normal(1.4 - 0.3 * p, 0.35), 0.5, 2.8)
        mgo = _clip_pos(rng.normal(29.0 + 6.5 * p + proj_mg_shift, 2.0), 22.0, 38.0)
        sio2 = _clip_pos(rng.normal(40.5 + 2.0 * p, 2.0), 34.0, 47.0)
        ni = _clip_pos(rng.normal(1.02 - 0.42 * p + proj_ni_shift, 0.16), 0.42, 1.45)
        co = _clip_pos(rng.normal(0.028, 0.008), 0.01, 0.06)
        cao = _clip_pos(rng.normal(0.45, 0.15), 0.10, 1.4)
        cr2o3 = _clip_pos(rng.normal(0.70, 0.18), 0.25, 1.4)
        mno = _clip_pos(rng.normal(0.18, 0.05), 0.06, 0.40)
    elif horizon == "BRK":
        fe2o3 = _clip_pos(rng.normal(8.8 - 0.8 * p + proj_fe_shift * 0.3, 0.9), 6.5, 11.8)
        al2o3 = _clip_pos(rng.normal(0.95, 0.22), 0.4, 1.8)
        mgo = _clip_pos(rng.normal(38.8 + 2.2 * p + proj_mg_shift * 0.4, 1.5), 34.5, 44.5)
        sio2 = _clip_pos(rng.normal(42.5, 1.5), 38.0, 47.0)
        ni = _clip_pos(rng.normal(0.28 + proj_ni_shift * 0.2, 0.05), 0.14, 0.46)
        co = _clip_pos(rng.normal(0.016, 0.004), 0.006, 0.032)
        cao = _clip_pos(rng.normal(0.65, 0.22), 0.15, 1.8)
        cr2o3 = _clip_pos(rng.normal(0.45, 0.10), 0.20, 0.85)
        mno = _clip_pos(rng.normal(0.12, 0.03), 0.05, 0.24)
    elif horizon == "CORESTONE":
        # Fresh unweathered peridotite boulder enclosed inside SAP (UMIA ~ 3-4 < 5, MgO > 37, Ni < 0.32)
        fe2o3 = _clip_pos(rng.normal(8.4, 0.7), 6.8, 10.2)
        al2o3 = _clip_pos(rng.normal(0.90, 0.18), 0.45, 1.5)
        mgo = _clip_pos(rng.normal(40.2, 1.2), 37.5, 43.5)
        sio2 = _clip_pos(rng.normal(42.8, 1.2), 40.0, 46.0)
        ni = _clip_pos(rng.normal(0.26, 0.04), 0.16, 0.33)
        co = _clip_pos(rng.normal(0.015, 0.003), 0.008, 0.025)
        cao = _clip_pos(rng.normal(0.60, 0.18), 0.20, 1.2)
        cr2o3 = _clip_pos(rng.normal(0.45, 0.09), 0.22, 0.75)
        mno = _clip_pos(rng.normal(0.12, 0.02), 0.06, 0.20)
    elif horizon == "FE_POCKET":
        # Ferruginous limonite pocket enclosed inside SAP (UMIA > 65, Fe2O3 > 52, MgO < 1.8)
        fe2o3 = _clip_pos(rng.normal(58.5, 3.0), 52.0, 66.0)
        al2o3 = _clip_pos(rng.normal(6.2, 1.0), 4.0, 9.0)
        mgo = _clip_pos(rng.normal(1.2, 0.3), 0.5, 1.9)
        sio2 = _clip_pos(rng.normal(9.0, 2.0), 4.5, 14.0)
        ni = _clip_pos(rng.normal(1.05, 0.15), 0.75, 1.35)
        co = _clip_pos(rng.normal(0.13, 0.03), 0.06, 0.22)
        cao = _clip_pos(rng.normal(0.10, 0.04), 0.03, 0.3)
        cr2o3 = _clip_pos(rng.normal(3.0, 0.5), 1.6, 4.5)
        mno = _clip_pos(rng.normal(0.90, 0.20), 0.35, 1.6)
    elif horizon == "AL_CLAY":
        # Non-lateritic aluminous clay cover (Al2O3 > 18%, MgO < 3%, Ni < 0.25%)
        fe2o3 = _clip_pos(rng.normal(24.0, 3.5), 15.0, 33.0)
        al2o3 = _clip_pos(rng.normal(21.5, 2.0), 18.2, 27.0)
        mgo = _clip_pos(rng.normal(1.5, 0.5), 0.4, 2.8)
        sio2 = _clip_pos(rng.normal(38.0, 4.0), 28.0, 48.0)
        ni = _clip_pos(rng.normal(0.18, 0.04), 0.08, 0.24)
        co = _clip_pos(rng.normal(0.02, 0.008), 0.005, 0.04)
        cao = _clip_pos(rng.normal(0.35, 0.12), 0.08, 0.9)
        cr2o3 = _clip_pos(rng.normal(0.85, 0.25), 0.3, 1.6)
        mno = _clip_pos(rng.normal(0.20, 0.07), 0.05, 0.45)
    else:
        raise ValueError(f"Unknown horizon: {horizon}")

    return {
        "ni": round(ni, 4),
        "co": round(co, 4),
        "fe2o3": round(fe2o3, 3),
        "mgo": round(mgo, 3),
        "al2o3": round(al2o3, 3),
        "sio2": round(sio2, 3),
        "cao": round(cao, 3),
        "cr2o3": round(cr2o3, 3),
        "mno": round(mno, 3),
    }


def _generate_gold_dataset(
    rng: np.random.Generator,
    projects: list[str],
    holes_per_proj: int,
    schema: str,
    non_brk_eoh_rate: float,
    corestone_hole_rate: float = 0.16,
    fepocket_hole_rate: float = 0.08,
    inject_human_errors: bool = True,
    al_clay_cover_rate: float = 0.0,
    missing_minor_oxides_rate: float = 0.0,
    extra_ni_shift: float = 0.0,
    include_extra_cols: bool = False,
) -> pd.DataFrame:
    """Generate a synthetic Gold or Blind drillhole dataset for Native 3 or Native 5."""
    rows: list[dict] = []

    for proj in projects:
        proj_fe = float(rng.normal(0.0, 1.8))
        proj_mg = float(rng.normal(0.0, 0.9))
        proj_ni = float(rng.normal(0.0, 0.08)) + extra_ni_shift

        for h_num in range(1, holes_per_proj + 1):
            hole_id = f"{proj}_{h_num:04d}"
            is_non_brk_eoh = rng.random() < non_brk_eoh_rate

            # Draw realistic layer thicknesses (1 m composites)
            if schema == "native3":
                t_ovb = 0
                t_lim = int(rng.integers(4, 10))
                t_sap = int(rng.integers(6, 13))
                t_bsap = 0
                t_brk = 0 if is_non_brk_eoh else int(rng.integers(3, 7))
                layer_specs = [("LIM", t_lim), ("SAP", t_sap), ("BRK", t_brk)]
            else:
                t_ovb = int(rng.integers(0, 4)) if rng.random() < 0.72 else 0
                t_lim = int(rng.integers(4, 9))
                t_sap = int(rng.integers(5, 11))
                t_bsap = int(rng.integers(2, 6)) if rng.random() < 0.85 else 0
                t_brk = 0 if is_non_brk_eoh else int(rng.integers(3, 6))
                layer_specs = [("OVB", t_ovb), ("LIM", t_lim), ("SAP", t_sap), ("BSAP", t_bsap), ("BRK", t_brk)]

            # Build baseline hole profile
            hole_rows: list[dict] = []
            depth = 0.0
            for dom, thk in layer_specs:
                for step in range(thk):
                    rel = step / max(thk - 1, 1)
                    chem = _sample_horizon_chem(rng, dom, rel, proj_fe, proj_mg, proj_ni)
                    rec = round(float(rng.uniform(0.85, 1.00)), 3)
                    if rng.random() < 0.03:
                        rec = round(float(rng.uniform(0.35, 0.65)), 3)
                    rec_row = {
                        "hole_id": hole_id,
                        "depth_from": depth,
                        "depth_to": depth + 1.0,
                        "core_rec": rec,
                        **chem,
                        "domain": dom,
                    }
                    if include_extra_cols:
                        rec_row["sample_id"] = f"SMP_{proj}_{h_num:04d}_{int(depth):02d}"
                        rec_row["litho_note"] = "synthetic_core"
                    hole_rows.append(rec_row)
                    depth += 1.0

            L = len(hole_rows)
            if L < 6:
                continue

            # Optional non-lateritic Al-clay cover at collar (Blind A triage verification)
            if al_clay_cover_rate > 0.0 and rng.random() < al_clay_cover_rate:
                clay_thk = int(rng.integers(2, 4))
                for idx in range(min(clay_thk, L)):
                    clay_chem = _sample_horizon_chem(rng, "AL_CLAY", idx / max(clay_thk, 1))
                    for k, v in clay_chem.items():
                        hole_rows[idx][k] = v

            # Inject strictly enclosed 1-2 m fresh-peridotite corestones inside SAP (VALID_COMPLEXITY!)
            sap_idxs = [i for i, r in enumerate(hole_rows) if r["domain"] == "SAP"]
            if len(sap_idxs) >= 5 and rng.random() < corestone_hole_rate:
                c_len = int(rng.integers(1, 3))  # 1 m or 2 m (<= 3.0 m)
                c_start = int(rng.integers(sap_idxs[0] + 1, sap_idxs[-1] - c_len))
                for idx in range(c_start, c_start + c_len):
                    cs_chem = _sample_horizon_chem(rng, "CORESTONE", 0.5)
                    for k, v in cs_chem.items():
                        hole_rows[idx][k] = v
                    # Domain label stays SAP (geologist validly bridged the <=3 m corestone!)

            # Inject strictly enclosed 1-2 m ferruginous limonite pockets inside SAP (VALID_COMPLEXITY!)
            elif len(sap_idxs) >= 5 and rng.random() < fepocket_hole_rate:
                p_len = int(rng.integers(1, 3))
                p_start = int(rng.integers(sap_idxs[0] + 1, sap_idxs[-1] - p_len))
                for idx in range(p_start, p_start + p_len):
                    fp_chem = _sample_horizon_chem(rng, "FE_POCKET", 0.5)
                    for k, v in fp_chem.items():
                        hole_rows[idx][k] = v

            # Inject ~1.5% realistic HUMAN_ERROR intervals (Pass-1 gross typos + Pass-2 shifted contacts)
            if inject_human_errors:
                err_draw = rng.random()
                if err_draw < 0.045:
                    # Pass-1 gross chemical typo: EOH BRK labeled LIM (or thick 4 m unenclosed mismatch)
                    brk_idxs = [i for i, r in enumerate(hole_rows) if r["domain"] == "BRK"]
                    if len(brk_idxs) >= 2:
                        for idx in brk_idxs[-2:]:
                            hole_rows[idx]["domain"] = "LIM"
                elif err_draw < 0.085:
                    # Pass-2 boundary-drag error: shift LIM/SAP contact down by 2-3 m into clean SAP
                    if len(sap_idxs) >= 5:
                        drag = int(rng.integers(2, 4))
                        for idx in sap_idxs[:drag]:
                            hole_rows[idx]["domain"] = "LIM"
                elif err_draw < 0.115:
                    # Pass-2 boundary-drag error: drag BRK upward 2-3 m into clean mineralized SAP
                    brk_idxs = [i for i, r in enumerate(hole_rows) if r["domain"] == "BRK"]
                    if len(sap_idxs) >= 5 and len(brk_idxs) >= 1:
                        drag = int(rng.integers(2, 4))
                        for idx in sap_idxs[-drag:]:
                            hole_rows[idx]["domain"] = "BRK"

            # Inject occasional -99 sentinels and NaN values (~1%)
            for r in hole_rows:
                if rng.random() < 0.005:
                    r["mgo"] = -99.0
                if rng.random() < 0.005:
                    r["sio2"] = np.nan
                if missing_minor_oxides_rate > 0.0 and rng.random() < missing_minor_oxides_rate:
                    r["al2o3"] = np.nan
                    r["cr2o3"] = np.nan
                    r["mno"] = np.nan

            rows.extend(hole_rows)

    return pd.DataFrame(rows)


def _generate_unlabeled_portfolio(
    rng: np.random.Generator,
    projects: list[str],
    holes_per_proj: int,
) -> pd.DataFrame:
    """Generate unlabeled raw-lithology portfolio (`portfolio_u.csv`) mirroring exploration logging.

    Uses raw logging codes (`OB`, `LIM`, `FSAP`, `SAP`, `RSAP`, `CST`, `BRK`) with ZERO explicit `OVB`,
    enclosed `<=3 m` `CST` corestones, basal `CST` touching `BRK`, `Core_Recovery` on 0-100% scale,
    and ~1.5% invalid codes (`VOID`, `TRP`, `NS`, `<EMPTY>`) + ~2% macro reversal holes.
    """
    rows: list[dict] = []

    for proj in projects:
        proj_fe = float(rng.normal(0.0, 1.5))
        proj_mg = float(rng.normal(0.0, 0.8))
        proj_ni = float(rng.normal(0.0, 0.07))

        for h_num in range(1, holes_per_proj + 1):
            hole_id = f"{proj}_{h_num:04d}"
            t_ob = int(rng.integers(0, 3)) if rng.random() < 0.45 else 0
            t_lim = int(rng.integers(4, 8))
            t_fsap = int(rng.integers(1, 4))
            t_sap = int(rng.integers(5, 10))
            t_rsap = int(rng.integers(2, 5))
            t_brk = int(rng.integers(3, 6)) if rng.random() < 0.90 else 0

            # Note: OB in raw logging maps geochemically to OVB/LIM; no explicit OVB code exists!
            specs = [
                ("OB", "OVB", t_ob),
                ("LIM", "LIM", t_lim),
                ("FSAP", "FSAP", t_fsap),
                ("SAP", "SAP", t_sap),
                ("RSAP", "RSAP", t_rsap),
                ("BRK", "BRK", t_brk),
            ]
            hole_rows: list[dict] = []
            depth = 0.0
            for log_code, chem_code, thk in specs:
                for step in range(thk):
                    rel = step / max(thk - 1, 1)
                    chem = _sample_horizon_chem(rng, chem_code, rel, proj_fe, proj_mg, proj_ni)
                    rec_pct = round(float(rng.uniform(82.0, 100.0)), 1)
                    if rng.random() < 0.05:
                        rec_pct = round(float(rng.uniform(35.0, 65.0)), 1)
                    hole_rows.append({
                        "hole_id": hole_id,
                        "depth_from": depth,
                        "depth_to": depth + 1.0,
                        "core_recovery": rec_pct,
                        **chem,
                        "domain_logging": log_code,
                    })
                    depth += 1.0

            # Inject enclosed <=2 m CST corestones inside SAP
            sap_idxs = [i for i, r in enumerate(hole_rows) if r["domain_logging"] == "SAP"]
            if len(sap_idxs) >= 5 and rng.random() < 0.25:
                c_len = int(rng.integers(1, 3))
                c_start = int(rng.integers(sap_idxs[0] + 1, sap_idxs[-1] - c_len))
                for idx in range(c_start, c_start + c_len):
                    cs_chem = _sample_horizon_chem(rng, "CORESTONE", 0.5)
                    for k, v in cs_chem.items():
                        hole_rows[idx][k] = v
                    hole_rows[idx]["domain_logging"] = "CST"

            # Inject basal CST touching BRK
            brk_idxs = [i for i, r in enumerate(hole_rows) if r["domain_logging"] == "BRK"]
            if len(brk_idxs) >= 2 and rng.random() < 0.20:
                hole_rows[brk_idxs[0]]["domain_logging"] = "CST"

            # Inject ~2% macro non-CST reversal holes (BRK followed by LIM)
            if len(hole_rows) >= 8 and rng.random() < 0.02:
                hole_rows[-1]["domain_logging"] = "LIM"

            # Inject occasional invalid logging codes (~1.5%)
            inv_choices = ["VOID", "TRP", "NS", ""]
            for r in hole_rows:
                if rng.random() < 0.012:
                    r["domain_logging"] = str(rng.choice(inv_choices))

            rows.extend(hole_rows)

    return pd.DataFrame(rows)


def generate_all(out_dir: Path, seed: int = 42) -> dict[str, Path]:
    """Generate all five synthetic benchmark CSV files deterministically."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    df_g3 = _generate_gold_dataset(
        rng, projects=["P3A", "P3B", "P3C", "P3D", "P3E", "P3F"], holes_per_proj=40,
        schema="native3", non_brk_eoh_rate=0.08, corestone_hole_rate=0.18, fepocket_hole_rate=0.08,
        inject_human_errors=True,
    )
    df_g5 = _generate_gold_dataset(
        rng, projects=["P5A", "P5B", "P5C", "P5D", "P5E", "P5F"], holes_per_proj=50,
        schema="native5", non_brk_eoh_rate=0.35, corestone_hole_rate=0.18, fepocket_hole_rate=0.08,
        inject_human_errors=True,
    )
    df_u = _generate_unlabeled_portfolio(
        rng, projects=["PU1", "PU2", "PU3", "PU4"], holes_per_proj=50,
    )
    df_ba = _generate_gold_dataset(
        rng, projects=["BA"], holes_per_proj=80,
        schema="native3", non_brk_eoh_rate=0.08, corestone_hole_rate=0.15, fepocket_hole_rate=0.06,
        inject_human_errors=False, al_clay_cover_rate=0.18, include_extra_cols=True,
    )
    df_bb = _generate_gold_dataset(
        rng, projects=["BB"], holes_per_proj=120,
        schema="native5", non_brk_eoh_rate=0.30, corestone_hole_rate=0.15, fepocket_hole_rate=0.06,
        inject_human_errors=False, missing_minor_oxides_rate=0.50, extra_ni_shift=-0.08,
    )

    files = {
        "gold_n3": (out_dir / "gold_n3.csv", df_g3),
        "gold_n5": (out_dir / "gold_n5.csv", df_g5),
        "portfolio_u": (out_dir / "portfolio_u.csv", df_u),
        "blind_a": (out_dir / "blind_a.csv", df_ba),
        "blind_b": (out_dir / "blind_b.csv", df_bb),
    }

    paths: dict[str, Path] = {}
    for key, (path, df) in files.items():
        df.to_csv(path, index=False)
        paths[key] = path
        print(f"  Wrote {path.name:16s}: {len(df):6,d} rows | {df['hole_id'].nunique():3d} holes")

    print(f"Generated synthetic nickel laterite benchmark in {time.time() - t0:.2f}s -> {out_dir}")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic synthetic nickel laterite benchmark CSVs.")
    parser.add_argument("--out-dir", default=str(ROOT_DIR / "data" / "synthetic"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate_all(Path(args.out_dir), seed=args.seed)


if __name__ == "__main__":
    main()
