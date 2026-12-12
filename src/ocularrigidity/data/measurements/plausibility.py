"""Implausible entries of the clinical databases, one row per flagged value.

Severities: ``impossible`` (outside any physical / physiological range),
``placeholder`` (a zero standing for a missing measurement), ``suspicious``
(inconsistent with the same eye's other values, or a same-day conflict) and
``copy`` (an identical value re-entered on the next day).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from ocularrigidity.consts import CLINICAL_VALUES_PATH, MEASUREMENTS_PATH

# : MeasureName -> (low, high, unit). Outside is impossible or non-physiological.
RANGES: dict[str, tuple[float, float, str]] = {
    "Axial Length": (19.0, 35.0, "mm"),
    "IOLMaster AL": (19.0, 35.0, "mm"),
    "CCT": (350.0, 750.0, "µm"),
    "CH": (2.0, 20.0, "mmHg"),
    "CRF": (2.0, 25.0, "mmHg"),
    "ORA CRF": (2.0, 25.0, "mmHg"),
    "Pascal IOP": (3.0, 70.0, "mmHg"),
    "Goldman IOP": (3.0, 70.0, "mmHg"),
    "IOPcc": (3.0, 70.0, "mmHg"),
    "IOPg": (3.0, 70.0, "mmHg"),
    "ORA IOPcc": (3.0, 70.0, "mmHg"),
    "ORA IOPg": (3.0, 70.0, "mmHg"),
    "Pascal OPA": (0.3, 10.0, "mmHg"),
    "Pascal Quality": (1.0, 5.0, "score"),
    "HR": (35.0, 180.0, "bpm"),
    "Systolic": (70.0, 250.0, "mmHg"),
    "Diastolic": (30.0, 150.0, "mmHg"),
    "MD": (-35.0, 5.0, "dB"),
    "PSD": (0.5, 20.0, "dB"),
    "VFI": (0.0, 100.0, "%"),
    "GCL Volume": (0.2, 2.0, "mm³"),
    "Global RNFL Thickness": (20.0, 200.0, "µm"),
    "G RNFL Thickness": (20.0, 200.0, "µm"),
    **{f"{s} RNFL Thickness": (5.0, 300.0, "µm") for s in ("T", "N", "TS", "TI", "NS", "NI")},
    **{f"{s} BMO MRW": (0.0, 800.0, "µm") for s in ("G", "T", "N", "TS", "TI", "NS", "NI")},
    "Visual Acuity": (-0.3, 3.0, "logMAR"),
    "Age": (18.0, 110.0, "years"),
}

# : MeasureName -> (minimum gap to the eye's other values, MAD multiplier).
# A value this far from the median of the same eye's *other* values is flagged.
LONGITUDINAL: dict[str, tuple[float, float]] = {
    "MD": (6.0, 5.0),
    "PSD": (5.0, 5.0),
    "Global RNFL Thickness": (25.0, 5.0),
    "G RNFL Thickness": (25.0, 5.0),
    "GCL Volume": (0.25, 5.0),
    "Pascal OPA": (4.0, 5.0),
}

# : Eye-level constants: the largest credible change between two measurements.
STABLE: dict[str, float] = {"Axial Length": 1.0, "IOLMaster AL": 1.0, "CCT": 60.0}

# : Measures that belong to one eye, so ``Eye`` must be OD or OS.
EYE_SPECIFIC = set(RANGES) - {"HR", "Systolic", "Diastolic", "Age"}

_CV_IDS = ["Id", "Cohort", "PatientId", "File", "Eye", "Date"]
COLUMNS = [
    "source", "row_id", "PatientId", "Date", "Eye", "MeasureName", "value",
    "severity", "rule", "reason",
]


def _measurements(path: str | Path) -> pd.DataFrame:
    with sqlite3.connect(path) as con:
        m = pd.read_sql_query(
            "SELECT Id, PatientId, Date, Eye, MeasureName, MeasureValue FROM Measurements",
            con,
        )
    m["value"] = pd.to_numeric(m["MeasureValue"], errors="coerce")
    m = m[m["MeasureName"].isin(RANGES) | m["MeasureName"].isin(LONGITUDINAL)]
    return m.rename(columns={"Id": "row_id"}).assign(source="Biomechanics.Measurements")


def _clinical_values(path: str | Path) -> pd.DataFrame:
    with sqlite3.connect(path) as con:
        wide = pd.read_sql_query("SELECT * FROM ClinicalValues", con)
    measures = [c for c in wide.columns if c in RANGES]
    long = wide.melt(
        id_vars=[c for c in _CV_IDS if c in wide.columns],
        value_vars=measures,
        var_name="MeasureName",
        value_name="MeasureValue",
    )
    long["value"] = pd.to_numeric(long["MeasureValue"], errors="coerce")
    long = long.dropna(subset=["value"])
    return long.rename(columns={"Id": "row_id"}).assign(source="ClinicalValues")


def _flag(df: pd.DataFrame, mask: pd.Series, severity: str, rule: str, reason) -> pd.DataFrame:
    out = df[mask].copy()
    out["severity"] = severity
    out["rule"] = rule
    out["reason"] = reason(out) if callable(reason) else reason
    return out


def _range_flags(df: pd.DataFrame) -> list[pd.DataFrame]:
    flags = []
    for name, (lo, hi, unit) in RANGES.items():
        d = df[df["MeasureName"] == name]
        bad = (d["value"] < lo) | (d["value"] > hi)
        flags.append(
            _flag(d, bad, "impossible", "range",
                  lambda x, lo=lo, hi=hi, unit=unit: [
                      f"{v:g} {unit} outside [{lo:g}, {hi:g}] {unit}" for v in x["value"]
                  ])
        )
    return flags


def _eye_flags(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["MeasureName"].isin(EYE_SPECIFIC)]
    eye = d["Eye"].astype(str).str.strip()
    return _flag(d, ~eye.isin(["OD", "OS"]), "suspicious", "eye",
                 lambda x: [f"eye-specific measure recorded with Eye='{e}'" for e in x["Eye"]])


def _duplicate_flags(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["source", "PatientId", "Date", "Eye", "MeasureName"]
    g = df.groupby(keys)["value"]
    spread = g.transform("max") - g.transform("min")
    scale = g.transform(lambda s: s.abs().median()).replace(0, np.nan)
    # Repeat readings in one session legitimately differ; only gross conflicts count.
    conflict = (g.transform("size") > 1) & (spread / scale > 0.50)
    return _flag(df, conflict, "suspicious", "duplicate",
                 lambda x: [f"same day/eye has conflicting values (spread {s:g})"
                            for s in spread[x.index]])


def _longitudinal_flags(df: pd.DataFrame) -> list[pd.DataFrame]:
    flags = []
    for name, (min_gap, k) in LONGITUDINAL.items():
        d = df[(df["MeasureName"] == name) & df["value"].notna()].copy()
        d["_eye"] = d["source"] + "|" + d["PatientId"].astype(str) + "|" + d["Eye"].astype(str)
        ref, mad = [], []
        for _, g in d.groupby("_eye"):
            vals = g["value"].to_numpy()
            for i in range(len(vals)):
                others = np.delete(vals, i)
                if len(others) < 3:
                    ref.append(np.nan); mad.append(np.nan); continue
                med = np.median(others)
                ref.append(med)
                mad.append(1.4826 * np.median(np.abs(others - med)))
            # keep alignment with g's index order
        order = [i for _, g in d.groupby("_eye") for i in g.index]
        d.loc[order, "_ref"] = ref
        d.loc[order, "_mad"] = mad
        gap = (d["value"] - d["_ref"]).abs()
        bad = (gap > min_gap) & (gap > k * d["_mad"].fillna(0))
        flags.append(
            _flag(d, bad, "suspicious", "longitudinal",
                  lambda x: [f"{v:g} vs median {r:g} of the eye's other values"
                             + (" (sign flip?)" if np.sign(v) != np.sign(r) and name == "MD" else "")
                             + (" (decimal shift?)" if r and 7 < abs(v / r) < 13 else "")
                             for v, r in zip(x["value"], x["_ref"])])
            .drop(columns=["_eye", "_ref", "_mad"])
        )
    return flags


def _stable_flags(df: pd.DataFrame) -> list[pd.DataFrame]:
    flags = []
    for name, max_change in STABLE.items():
        d = df[(df["MeasureName"] == name) & df["value"].notna()].copy()
        eye = d["source"] + "|" + d["PatientId"].astype(str) + "|" + d["Eye"].astype(str)
        med = d.groupby(eye)["value"].transform("median")
        n = d.groupby(eye)["value"].transform("size")
        bad = (n >= 2) & ((d["value"] - med).abs() > max_change / 2) & (
            d.groupby(eye)["value"].transform(lambda s: s.max() - s.min()) > max_change
        )
        flags.append(
            _flag(d, bad, "suspicious", "stable",
                  lambda x, m=med: [f"{v:g} vs eye median {r:g}; should be stable (>{max_change:g} change)"
                                    for v, r in zip(x["value"], m[x.index])])
        )
    return flags


def _placeholder_flags(df: pd.DataFrame) -> pd.DataFrame:
    """MD and PSD both exactly 0 on the same day: a missing field, not a perfect one."""
    vf = df[df["MeasureName"].isin(["MD", "PSD"])]
    zero = vf[vf["value"] == 0]
    both = zero.groupby(["source", "PatientId", "Date", "Eye"])["MeasureName"].transform("nunique") == 2
    keys = zero[both].set_index(["source", "PatientId", "Date", "Eye"]).index
    mask = vf.set_index(["source", "PatientId", "Date", "Eye"]).index.isin(keys) & (vf["value"] == 0).to_numpy()
    return _flag(vf, pd.Series(mask, index=vf.index), "placeholder", "zero_placeholder",
                 "MD = PSD = 0 on the same day: missing field stored as 0")


def _next_day_copy_flags(df: pd.DataFrame) -> pd.DataFrame:
    """The later of two identical values for the same eye and measure on consecutive days."""
    d = df[df["value"].notna()].copy()
    d["_d"] = pd.to_datetime(d["Date"], errors="coerce")
    keys = ["source", "PatientId", "Eye", "MeasureName", "value"]
    prev = d[keys + ["_d"]].assign(_d=d["_d"] + pd.Timedelta(days=1)).drop_duplicates()
    hit = d.reset_index().merge(prev, on=keys + ["_d"], how="inner").set_index("index").index
    return _flag(d.drop(columns="_d"), pd.Series(d.index.isin(hit), index=d.index), "copy",
                 "next_day_copy", "identical to the same measure the day before")


def _blood_pressure_flags(df: pd.DataFrame) -> pd.DataFrame:
    bp = df[df["MeasureName"].isin(["Systolic", "Diastolic"])]
    wide = bp.pivot_table(index=["source", "PatientId", "Date"], columns="MeasureName",
                          values="value", aggfunc="first").dropna()
    bad = wide[wide["Systolic"] <= wide["Diastolic"]]
    if bad.empty:
        return pd.DataFrame(columns=COLUMNS)
    keys = bp.set_index(["source", "PatientId", "Date"]).index.isin(bad.index)
    return _flag(bp, pd.Series(keys, index=bp.index), "impossible", "blood_pressure",
                 "systolic <= diastolic on the same day")


def _patient_flags(path: str | Path) -> pd.DataFrame:
    with sqlite3.connect(path) as con:
        pat = pd.read_sql_query("SELECT PatientId, DOB, Sex FROM Patients", con)
        first = pd.read_sql_query(
            "SELECT PatientId, MIN(Date) AS first_visit FROM Measurements GROUP BY PatientId", con
        )
    pat = pat.merge(first, on="PatientId", how="left")
    dob = pd.to_datetime(pat["DOB"], errors="coerce")
    age = (pd.to_datetime(pat["first_visit"], errors="coerce") - dob).dt.days / 365.25
    out = []
    for mask, reason in (
        (dob.isna() & pat["DOB"].notna(), "DOB not a date"),
        (age < 18, "age < 18 at first visit"),
        (age > 110, "age > 110 at first visit"),
        (~pat["Sex"].isin(["M", "F"]), "Sex not M/F"),
    ):
        p = pat[mask].copy()
        p["reason"] = [f"{reason} (DOB={d}, Sex={s})" for d, s in zip(p["DOB"], p["Sex"])]
        out.append(p)
    p = pd.concat(out)
    return p.assign(source="Biomechanics.Patients", row_id=np.nan, Date=p["first_visit"],
                    Eye=None, MeasureName="DOB/Sex", value=np.nan,
                    severity="suspicious", rule="patient")


def find_implausible(
    measurements_path: str | Path = MEASUREMENTS_PATH,
    clinical_values_path: str | Path | None = CLINICAL_VALUES_PATH,
) -> pd.DataFrame:
    """Every implausible entry of Biomechanics.db and ClinicalValues, with a reason."""
    frames = [_measurements(measurements_path)]
    if clinical_values_path is not None and Path(clinical_values_path).exists():
        frames.append(_clinical_values(clinical_values_path))
    df = pd.concat(frames, ignore_index=True)
    df["Eye"] = df["Eye"].astype(str).str.strip()

    flags = (
        _range_flags(df)
        + _longitudinal_flags(df)
        + _stable_flags(df)
        + [_duplicate_flags(df), _blood_pressure_flags(df), _eye_flags(df),
           _placeholder_flags(df), _next_day_copy_flags(df)]
        + [_patient_flags(measurements_path)]
    )
    out = pd.concat([f for f in flags if not f.empty], ignore_index=True)[COLUMNS]
    # One row per entry: impossible beats suspicious, reasons joined.
    rank = {"placeholder": 0, "impossible": 1, "suspicious": 2, "copy": 3}
    out["_rank"] = out["severity"].map(rank)
    key = ["source", "row_id", "PatientId", "Date", "Eye", "MeasureName", "value"]
    out = (
        out.sort_values("_rank")
        .groupby(key, dropna=False, sort=False)
        .agg(severity=("severity", "first"),
             rule=("rule", lambda s: ", ".join(dict.fromkeys(s))),
             reason=("reason", lambda s: "; ".join(dict.fromkeys(s))))
        .reset_index()
    )
    out["_rank"] = out["severity"].map(rank)
    return (
        out.sort_values(["_rank", "MeasureName", "PatientId", "Date"])
        .drop(columns="_rank")
        .reset_index(drop=True)
    )
