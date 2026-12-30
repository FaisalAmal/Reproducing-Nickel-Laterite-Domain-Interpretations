"""Data loading, assay standardization (Fe -> Fe2O3), sentinel cleaning, and native schema handling.

Standardized domain schemas:
  - Native 3-Domain (`native3`): LIM (0) -> SAP (1) -> BRK (2)
  - Native 5-Domain (`native5`): OVB (0) -> LIM (1) -> SAP (2) -> BSAP (3) -> BRK (4)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FE_TO_FE2O3 = 1.4297

# Nine core assays used for modeling (project-specific / high-missingness columns excluded)
ASSAY_COLUMNS = [
    "ni",
    "co",
    "fe2o3",
    "mgo",
    "al2o3",
    "sio2",
    "cao",
    "cr2o3",
    "mno",
]

DOMAIN_ORDER_3 = ["LIM", "SAP", "BRK"]
DOMAIN_ORDER_5 = ["OVB", "LIM", "SAP", "BSAP", "BRK"]

DOMAIN_ORDER = DOMAIN_ORDER_3
DOMAIN_TO_INT = {d: i for i, d in enumerate(DOMAIN_ORDER_3)}
INT_TO_DOMAIN = {i: d for i, d in enumerate(DOMAIN_ORDER_3)}


def extract_project_prefix(hole_ids: pd.Series) -> pd.Series:
    """Extract project/block prefix from `hole_id` for grouped Leave-Projects-Out CV.

    Supports both delimiter-separated IDs (e.g., `P3A_0001` -> `P3A`, `BLK2-0042` -> `BLK2`)
    and concatenated alphanumeric IDs (e.g., `PROJ00123` -> `PROJ`).
    """
    s = hole_ids.astype(str).str.strip()
    delim = s.str.extract(r"^([A-Za-z][A-Za-z0-9]*?)[_-]\d", expand=False)
    alpha = s.str.extract(r"^([A-Za-z]+)", expand=False)
    return delim.fillna(alpha).fillna("OTHER")


def normalize_core_recovery(series: pd.Series) -> np.ndarray:
    """Normalize core recovery to [0, 2] fraction scale (converts 0-100% scale automatically)."""
    vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    vals = np.where(vals < 0.0, np.nan, vals)
    finite = vals[np.isfinite(vals)]
    if len(finite) > 0 and float(np.nanpercentile(finite, 95)) > 2.0:
        vals = vals / 100.0
    return np.clip(vals, 0.0, 2.0).astype(np.float32)


def load_and_clean_assays(
    csv_path: str,
    require_target: bool = True,
    schema: str = "native3",
) -> pd.DataFrame:
    """Load drillhole assay CSV, clean negative sentinels, convert Fe -> Fe2O3, and standardize domains.

    Parameters
    ----------
    csv_path : str
        Path to drillhole assay CSV.
    require_target : bool
        If True, requires a `domain` column and validates integer target labels.
    schema : {'native3', 'native5', 'unified3', 'raw'}
        - 'native3'  : Keeps only native 3-domain projects (no OVB/BSAP; excludes DIST holes)
                       with labels LIM(0), SAP(1), BRK(2).
        - 'native5'  : Keeps only native 5-domain projects (projects containing BSAP)
                       with labels OVB(0), LIM(1), SAP(2), BSAP(3), BRK(4) (maps DIST -> OVB).
        - 'unified3' : Maps DIST -> OVB -> LIM and BSAP -> SAP across all projects.
        - 'raw'      : Cleans assays and keeps uppercased `domain_raw` without filtering.
    """
    header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    lower_map = {c.strip().lower(): c for c in header}

    needed_lower = ["hole_id", "depth_from", "depth_to"] + ASSAY_COLUMNS + ["fe", "core_rec", "core_recovery"]
    if require_target or "domain" in lower_map:
        needed_lower.append("domain")

    usecols = [lower_map[c] for c in needed_lower if c in lower_map]
    df = pd.read_csv(csv_path, usecols=usecols, low_memory=False)
    df.columns = [c.strip().lower() for c in df.columns]

    for req in ("hole_id", "depth_from", "depth_to"):
        if req not in df.columns:
            raise ValueError(f"Missing required column '{req}' in {csv_path}")

    df["hole_id"] = df["hole_id"].astype(str).str.strip()
    df["depth_from"] = pd.to_numeric(df["depth_from"], errors="coerce")
    df["depth_to"] = pd.to_numeric(df["depth_to"], errors="coerce")

    numeric_candidates = [c for c in ASSAY_COLUMNS + ["fe"] if c in df.columns]
    for col in numeric_candidates:
        vals = pd.to_numeric(df[col], errors="coerce").astype("float32")
        df[col] = vals.where(vals >= 0, np.nan)

    # Standardize elemental Fe to ferric oxide Fe2O3 (1.4297 * Fe where Fe2O3 is absent)
    if "fe2o3" not in df.columns:
        if "fe" not in df.columns:
            raise ValueError("Dataset must contain either 'fe' or 'fe2o3'.")
        df["fe2o3"] = (df["fe"] * np.float32(FE_TO_FE2O3)).astype("float32")
    elif "fe" in df.columns:
        df["fe2o3"] = df["fe2o3"].fillna(df["fe"] * np.float32(FE_TO_FE2O3)).astype("float32")

    if "fe" in df.columns:
        df = df.drop(columns=["fe"])

    for col in ASSAY_COLUMNS:
        if col not in df.columns:
            df[col] = np.float32(np.nan)

    # Normalize optional core recovery column to fraction [0, 1]
    if "core_rec" in df.columns:
        df["core_rec"] = normalize_core_recovery(df["core_rec"])
    elif "core_recovery" in df.columns:
        df["core_rec"] = normalize_core_recovery(df["core_recovery"])
        df = df.drop(columns=["core_recovery"])

    df["project_prefix"] = extract_project_prefix(df["hole_id"])

    if "domain" in df.columns:
        raw_dom = df["domain"].astype(str).str.strip().str.upper()
        df["domain_raw"] = raw_dom

        if schema == "unified3":
            dom_5 = raw_dom.replace({"DIST": "OVB"})
            dom_3 = dom_5.replace({"OVB": "LIM", "BSAP": "SAP"})
            df["domain_3"] = dom_3
            df["target"] = df["domain_3"].map({d: i for i, d in enumerate(DOMAIN_ORDER_3)})
        elif schema == "native3":
            proj_sets = df.groupby("project_prefix")["domain_raw"].apply(set)
            native3_prefixes = proj_sets[proj_sets.apply(lambda s: ("BSAP" not in s) and ("OVB" not in s))].index
            df = df[df["project_prefix"].isin(native3_prefixes)].copy()
            dist_holes = set(df.loc[df["domain_raw"] == "DIST", "hole_id"])
            if dist_holes:
                df = df[~df["hole_id"].isin(dist_holes)].copy()
            df["domain_3"] = df["domain_raw"]
            df["target"] = df["domain_3"].map({d: i for i, d in enumerate(DOMAIN_ORDER_3)})
        elif schema == "native5":
            proj_sets = df.groupby("project_prefix")["domain_raw"].apply(set)
            native5_prefixes = proj_sets[proj_sets.apply(lambda s: "BSAP" in s)].index
            df = df[df["project_prefix"].isin(native5_prefixes)].copy()
            df["domain_5"] = df["domain_raw"].replace({"DIST": "OVB"})
            df["target"] = df["domain_5"].map({d: i for i, d in enumerate(DOMAIN_ORDER_5)})
        elif schema == "raw":
            pass
        else:
            raise ValueError(f"Unknown schema: {schema}")

        if require_target and schema != "raw":
            if df["target"].isna().any():
                unknown = df.loc[df["target"].isna(), "domain_raw"].unique().tolist()
                raise ValueError(f"Unrecognized domain labels for schema '{schema}': {unknown}")
            df["target"] = df["target"].astype("int8")

    # Sort strictly down-hole within each drillhole using stable mergesort
    df = df.sort_values(["hole_id", "depth_from", "depth_to"], kind="mergesort").reset_index(drop=True)
    return df


def load_with_original_columns(
    csv_path: str,
    require_target: bool = False,
    schema: str = "raw",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load cleaned modeling DataFrame and row-aligned original input DataFrame (all extra columns intact)."""
    clean_df = load_and_clean_assays(csv_path, require_target=require_target, schema=schema)

    orig_df = pd.read_csv(csv_path, low_memory=False)
    lower_map = {c.strip().lower(): c for c in orig_df.columns}
    hid_col = lower_map["hole_id"]
    df_col = lower_map["depth_from"]
    dt_col = lower_map["depth_to"]

    orig_df["_sort_hid"] = orig_df[hid_col].astype(str).str.strip()
    orig_df["_sort_from"] = pd.to_numeric(orig_df[df_col], errors="coerce")
    orig_df["_sort_to"] = pd.to_numeric(orig_df[dt_col], errors="coerce")
    orig_df = (
        orig_df.sort_values(["_sort_hid", "_sort_from", "_sort_to"], kind="mergesort")
        .drop(columns=["_sort_hid", "_sort_from", "_sort_to"])
        .reset_index(drop=True)
    )

    if len(orig_df) != len(clean_df):
        raise RuntimeError(
            f"Row count mismatch between original ({len(orig_df)}) and cleaned ({len(clean_df)}) DataFrames."
        )

    return clean_df, orig_df
