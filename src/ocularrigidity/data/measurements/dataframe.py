import sqlite3
from pathlib import Path
from typing import Optional

import pandas as pd

from ocularrigidity.consts import CLEAN_MEASUREMENTS_PATH, STUDY_PATH
from ocularrigidity.data.measurements.studies import Study

# ---------------------------------------------------------------------------
VISIT_EYE = ["PatientId", "Eye", "Date"]
EYE = ["PatientId", "Eye"]
VISIT = ["PatientId", "Date"]

# : Which PLEX video a row stands for -> (plex_video.region, legacy MeasureName).
VIDEO_KINDS = {
    "macular": ("MACULA", "PLEX Macular Video"),
    "onh": ("ONH", "PLEX ONH Video"),
}

# : Misregistration reasons that do not apply to a region: the disc has no
# choroid, so every ONH video has low coverage and empty columns.
QC_REASONS_IGNORED = {"macular": (), "onh": ("low coverage", "empty columns")}

# : Output column -> (source MeasureName values, join keys).
MEASURE_SPECS: dict[str, tuple[list[str], list[str]]] = {
    "OPA": (["Pascal OPA"], VISIT_EYE),
    "IOPg": (["ORA IOPg", "IOPg"], VISIT_EYE),
    "IOPcc": (["ORA IOPcc", "IOPcc"], VISIT_EYE),
    "AxialLength": (["IOLMaster AL", "Axial Length"], EYE),
    "CCT": (["CCT"], EYE),
    "CH": (["CH"], EYE),
    "CRF": (["ORA CRF", "CRF"], EYE),
    "HR": (["HR"], VISIT),
    "Systolic": (["Systolic"], VISIT),
    "Diastolic": (["Diastolic"], VISIT),
}

# : Clean-db ocular_measurement.variable -> legacy MeasureName.
CLEAN_VARIABLES = {
    "GOLDMANN_IOP": "Goldman IOP",
    "PASCAL_IOP": "Pascal IOP",
    "PASCAL_OPA": "Pascal OPA",
    "PASCAL_QUALITY": "Pascal Quality",
    "PASCAL_HEART_RATE": "HR",
    "ORA_IOPG": "ORA IOPg",
    "ORA_IOPCC": "ORA IOPcc",
    "ORA_CRF": "ORA CRF",
    "ORA_CH": "CH",
    "AXIAL_LENGTH": "Axial Length",
    "CCT": "CCT",
    "VISUAL_ACUITY": "Visual Acuity",
}

ONH_SECTOR_CODES = ["G", "T", "TS", "TI", "N", "NS", "NI"]


def _onh_sector_query(table: str, value: str, suffix: str, where: str = "") -> str:
    """One row per ONH scan, one ``"<sector> <suffix>"`` column per sector."""
    pivot = ",\n".join(
        f"MAX(CASE WHEN v.sector = '{c}' THEN v.{value} END) AS \"{c} {suffix}\""
        for c in ONH_SECTOR_CODES
    )
    return f"""
        SELECT p.legacy_patient_id AS PatientId, s.laterality AS Eye,
               s.acquired_on AS Date, {pivot}
        FROM {table} v
        JOIN onh_scan s ON s.id = v.scan_id
        JOIN patients p ON p.patient_id = s.patient_id
        {where}
        GROUP BY s.id
        """


# : Output columns -> query of (PatientId, Eye, Date, *columns) on the clean db,
# matched to the nearest video date within a tolerance.
DATED_MEASURES: dict[str, tuple[list[str], str]] = {
    "VF": (
        ["MD", "PSD"],
        """
        SELECT p.legacy_patient_id AS PatientId, f.laterality AS Eye,
               f.acquired_on AS Date, f.md_db AS MD, f.psd_db AS PSD
        FROM visual_field f JOIN patients p USING (patient_id)
        WHERE f.program = '24-2'
        """,
    ),
    "RNFL": (
        [f"{c} RNFL Thickness" for c in ONH_SECTOR_CODES],
        _onh_sector_query(
            "onh_rnfl_value", "rnfl_um", "RNFL Thickness", "WHERE v.ring_diameter_mm = 3.5"
        ),
    ),
    "MRW": (
        [f"{c} BMO MRW" for c in ONH_SECTOR_CODES],
        _onh_sector_query("onh_mrw_value", "mrw_um", "BMO MRW"),
    ),
}


def _merge_nearest(
    df: pd.DataFrame, aux: pd.DataFrame, name: str, tolerance_days: int
) -> pd.DataFrame:
    """Per (PatientId, Eye), the ``aux`` exam nearest to the row's Date within the tolerance; same-day exams averaged."""
    aux = aux.groupby(EYE + ["Date"], as_index=False).mean(numeric_only=True)
    aux["_date"] = pd.to_datetime(aux["Date"])
    aux = aux.rename(columns={"Date": f"{name}_Date"}).sort_values("_date")
    left = df.assign(_date=pd.to_datetime(df["Date"]), _order=range(len(df)))
    out = pd.merge_asof(
        left.sort_values("_date"),
        aux,
        on="_date",
        by=EYE,
        direction="nearest",
        tolerance=pd.Timedelta(days=tolerance_days),
    )
    out[f"{name}_gap_days"] = (
        pd.to_datetime(out[f"{name}_Date"]) - out["_date"]
    ).dt.days
    out = out.sort_values("_order").drop(columns=["_date", "_order", f"{name}_Date"])
    return out.set_index(df.index)


def load_clean_values(path: Path = CLEAN_MEASUREMENTS_PATH) -> pd.DataFrame:
    """Clinical values of the clean db in the legacy long format (PatientId, Eye, Date, MeasureName, MeasureValue)."""
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as con:
        ocular = pd.read_sql_query(
            """
            SELECT p.legacy_patient_id AS PatientId, m.laterality AS Eye,
                   m.acquired_on AS Date, m.variable, m.device, m.value AS MeasureValue
            FROM ocular_measurement m JOIN patients p USING (patient_id)
            """,
            con,
        )
        vitals = pd.read_sql_query(
            """
            SELECT p.legacy_patient_id AS PatientId, 'other' AS Eye, v.acquired_on AS Date,
                   v.systolic_mmhg AS Systolic, v.diastolic_mmhg AS Diastolic,
                   v.heart_rate_bpm AS HR
            FROM vitals v JOIN patients p USING (patient_id)
            """,
            con,
        )

    ocular["MeasureName"] = ocular["variable"].map(CLEAN_VARIABLES)
    ocular.loc[
        (ocular["variable"] == "AXIAL_LENGTH") & (ocular["device"] == "IOLMaster"),
        "MeasureName",
    ] = "IOLMaster AL"
    vitals = vitals.melt(
        id_vars=["PatientId", "Eye", "Date"],
        var_name="MeasureName",
        value_name="MeasureValue",
    ).dropna(subset=["MeasureValue"])

    cols = ["PatientId", "Eye", "Date", "MeasureName", "MeasureValue"]
    return pd.concat([ocular[cols], vitals[cols]], ignore_index=True)


def _merge_measure(df, df_aux, name, measure_names, on_keys, numeric=False):
    """Merge a single derived column, selecting from `measure_names` in priority order."""
    aux = df_aux[df_aux["MeasureName"].isin(measure_names)].copy()
    if aux.empty:
        df[name] = pd.NA
        return df

    rank = {m: i for i, m in enumerate(measure_names)}
    aux["_rank"] = aux["MeasureName"].map(rank)

    # one value per key: preferred instrument first, then most recent date
    aux = (
        aux.sort_values(["_rank", "Date"], ascending=[True, False])
        .groupby(on_keys, as_index=False)["MeasureValue"]
        .first()
        .rename(columns={"MeasureValue": name})
    )

    out = df.merge(aux, on=on_keys, how="left")
    if numeric:
        out[name] = pd.to_numeric(out[name], errors="coerce")
    return out


def load_videos(
    video_kind: str = "macular", path: Path = CLEAN_MEASUREMENTS_PATH
) -> pd.DataFrame:
    """PLEX videos of ``video_kind`` from the clean db, in the legacy row format."""
    region, measure_name = VIDEO_KINDS[video_kind]
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as con:
        return pd.read_sql_query(
            """
            SELECT v.id AS Id, p.legacy_patient_id AS PatientId, v.acquired_on AS Date,
                   substr(v.acquired_at, 1, 8) AS Time, v.laterality AS Eye,
                   ? AS MeasureName, v.file_path AS MeasureValue
            FROM plex_video v JOIN patients p USING (patient_id)
            WHERE v.region = ?
            ORDER BY v.id
            """,
            con,
            params=(measure_name, region),
        )


def load_measurements(
    tolerance_days: int = 30,
    which_study: Optional[Study] = None,
    iop_instrument: str = "Pascal IOP",  # 'Pascal IOP' (diastolic) matches Pascal OPA
    video_kind: str = "macular",
    verbose: bool = False,
) -> pd.DataFrame:
    """One row per Plex video of ``video_kind`` (see VIDEO_KINDS), with every clinical measure merged on their natural grain (see MEASURE_SPECS).

    MD/PSD (24-2), RNFL (3.5 mm ring) and BMO MRW, every sector, come from the exam nearest
    to the video within ``tolerance_days``; ``<VF|RNFL|MRW>_gap_days`` is exam
    date minus video date.
    """
    df = load_videos(video_kind).dropna(subset=["MeasureValue"])
    full_raw_df = load_clean_values()

    # UNC paths on a decommissioned share
    df = df[~df["MeasureValue"].str.startswith("\\\\Usereve")].copy()
    df = df.drop_duplicates(subset=["PatientId", "Eye", "Date", "MeasureValue"])
    df["YearMonth"] = pd.to_datetime(df["Date"]).dt.to_period("M")
    df["Year"] = pd.to_datetime(df["Date"]).dt.to_period("Y")
    if verbose:
        print(f"Loaded {len(df)} video measurements after cleaning.")

    df = _merge_measure(
        df,
        full_raw_df,
        "IOP",
        measure_names=[iop_instrument],
        on_keys=VISIT_EYE,
        numeric=True,
    )
    if verbose:
        n = df["IOP"].notna().sum()
        print(f"After merging IOP ({iop_instrument}), {n}/{len(df)} have a value.")

    for name, (measure_names, on_keys) in MEASURE_SPECS.items():
        df = _merge_measure(df, full_raw_df, name, measure_names, on_keys, numeric=True)
        if verbose:
            n = df[name].notna().sum()
            grain = "/".join(on_keys)
            print(f"After merging {name} on ({grain}), {n}/{len(df)} have a value.")

    with sqlite3.connect(f"file:{CLEAN_MEASUREMENTS_PATH}?mode=ro", uri=True) as con:
        for key, (cols, query) in DATED_MEASURES.items():
            df = _merge_nearest(df, pd.read_sql_query(query, con), key, tolerance_days)
            if verbose:
                n = df[cols[0]].notna().sum()
                print(
                    f"After merging {'/'.join(cols)} within {tolerance_days} days, "
                    f"{n}/{len(df)} have a value."
                )

    if which_study is not None:
        with sqlite3.connect(STUDY_PATH) as con:
            study_df = pd.read_sql_query(
                "SELECT PatientId, Eye FROM Studies WHERE Study = ?",
                con,
                params=(which_study.value,),
            )
        study_df["Eye"] = study_df["Eye"].astype(str).str.strip()
        members = set(
            map(tuple, study_df.drop_duplicates()[["PatientId", "Eye"]].to_numpy())
        )
        keep = [
            (pid, eye) in members
            for pid, eye in zip(df["PatientId"], df["Eye"].astype(str).str.strip())
        ]
        df = df[keep].copy()
        # Constant by construction: the rows that survive are exactly the ones
        # enrolled in `which_study`.
        df["Study"] = which_study.value
        if verbose:
            n_pat = df["PatientId"].nunique()
            print(
                f"After filtering to study '{which_study.value}', {len(df)} rows "
                f"({n_pat} patients) remain."
            )

    df = manual_correction(df)

    return df


def filter_misregistration(df, misregration, region: str = "macular"):
    if isinstance(misregration, str):
        misregration = Path(misregration)
    if isinstance(misregration, Path) and misregration.exists():
        misreg = pd.read_csv(misregration)

    ignored = QC_REASONS_IGNORED[region]
    if ignored:
        reasons = misreg["reasons"].fillna("").str.split("; ")
        misreg = misreg.assign(
            flag=[
                any(r and not r.startswith(ignored) for r in rs) for rs in reasons
            ]
        )
    misreg_cases = misreg[misreg.flag].video.unique()
    df = df[~df["video"].isin(misreg_cases)]
    return df


def manual_correction(df: pd.DataFrame) -> pd.DataFrame:
    """Apply manual corrections to the given dataframe"""

    df.loc[
        (df.PatientId == 686) & (df.Date == "2025-02-19") & (df.Eye == "OS"), "OPA"
    ] = 3.62
    return df
