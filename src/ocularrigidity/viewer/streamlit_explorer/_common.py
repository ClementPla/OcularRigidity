"""Shared Streamlit helpers: cached loaders and the sidebar method selector."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import NamedTuple, Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.io as pio
import streamlit as st
import streamlit.components.v1 as components
from plotly.offline import get_plotlyjs_version

from ocularrigidity.consts import OUTPUT_ROOT, _env_path
from ocularrigidity.data.measurements.cohort import (
    DEFAULT_MEASURES,
    REGION_PREFIX,
    build_cohort,
    cohort_to_long,
    load_excluded_cases,
    load_video_list,
)
from ocularrigidity.data.measurements.dataframe import filter_misregistration
from ocularrigidity.data.measurements.pulsation_results import load_pulsation_results
from ocularrigidity.data.measurements.studies import Study
from ocularrigidity.viewer import cohort_data as C
from ocularrigidity.viewer import longitudinal as L

HOVER_IDS = ("case_id", "PatientId", "Date", "Eye")

REGION_LABELS = {"macular": "Macula", "onh": "ONH"}

# : Browser-side statistics for :func:`show_regression`.
_LIVE_STATS_JS = (Path(__file__).parent / "_live_stats.js").read_text()

DEFAULT_EXPLORER_ROOT = _env_path(
    "OCULARRIGIDITY_EXPLORER_ROOT", OUTPUT_ROOT / "FullPipeline-SINC-PlexAll"
)
_PLOTLY_JS = f"https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"


class Selection(NamedTuple):
    """What the sidebar picked."""

    root: str
    iop: str
    study: Study | None
    exclude_qc: bool
    region: str = "macular"
    excluded_videos: frozenset[str] = frozenset()
    min_delta_ct_um: float = 0.0

    @property
    def cohort_label(self) -> str:
        study = self.study.value if self.study else "all studies"
        return f"{REGION_LABELS[self.region]} · {study}"

    @property
    def paired_prefix(self) -> str:
        """Prefix of the other region's columns in the cohort table."""
        return next(p for r, p in REGION_PREFIX.items() if r != self.region)


@st.cache_data(show_spinner="Building the cohort table…")
def cached_cohort(sel: Selection) -> pd.DataFrame:
    """The one wide table every cohort page reads"""
    df = build_cohort(
        sel.root,
        study=sel.study,
        iop_instrument=sel.iop,
        exclude_qc=sel.exclude_qc,
        exclude_videos=sel.excluded_videos,
        region=sel.region,
    )
    return _apply_delta_ct_floor(df, sel)


def _apply_delta_ct_floor(df: pd.DataFrame, sel: Selection) -> pd.DataFrame:
    """Drop rows under the ΔCT floor; blank the paired region's metrics under it."""
    floor_mm = sel.min_delta_ct_um / 1000.0
    if floor_mm <= 0:
        return df
    attrs = df.attrs
    out = df[df["deltaCT"] >= floor_mm].copy()
    prefix = sel.paired_prefix
    paired_dct = f"{prefix}deltaCT"
    if paired_dct in out.columns:
        paired = [
            c
            for c in out.columns
            if c.startswith(prefix) and c != f"{prefix}n_videos"
        ]
        out.loc[~(out[paired_dct] >= floor_mm), paired] = np.nan
    out.attrs = attrs
    return out


@st.cache_data(show_spinner=False)
def cached_cycles(sel: Selection) -> pd.DataFrame:
    """Per-(video, cardiac cycle) metrics"""
    cases, cycles = load_pulsation_results(Path(sel.root), region=sel.region)
    cycles = filter_misregistration(
        cycles, Path(sel.root) / "misregistration_flags.csv", region=sel.region
    )
    cycles = cycles.rename(columns={"caseId_path": "video"})
    if sel.exclude_qc:
        cycles = cycles[~cycles["video"].isin(load_excluded_cases())]
    cycles = cycles[~cycles["video"].isin(sel.excluded_videos)]
    if sel.min_delta_ct_um > 0:
        low = cases.loc[cases["deltaCT"] < sel.min_delta_ct_um / 1000.0, "video"]
        cycles = cycles[~cycles["video"].isin(set(low))]
    return cycles


@st.cache_data(show_spinner="Melting the measures…")
def cached_clinical_long(sel: Selection) -> pd.DataFrame:
    """The cohort table in the long shape the longitudinal designs read."""
    return cohort_to_long(cached_cohort(sel))


@st.cache_data(show_spinner=False)
def cached_design(
    sel: Selection,
    probe: str,
    design: str,
    measure: str,
    params: tuple[tuple[str, object], ...],
) -> tuple[pd.DataFrame, str, str]:
    """One design's plotting frame"""
    return L.build(design, cached_clinical_long(sel), probe, measure, dict(params))


@st.cache_data(show_spinner="Screening every clinical measure…")
def cached_screen(
    sel: Selection, probe: str, design: str, params: tuple[tuple[str, object], ...]
) -> pd.DataFrame:
    """Rank every measure under one design"""
    long_df = cached_clinical_long(sel)
    return L.screen(design, long_df, probe, available_measures(long_df), dict(params))


def available_measures(long_df: pd.DataFrame) -> list[str]:
    """Measures present in the long frame, the ones worth testing first."""
    present = list(dict.fromkeys(long_df["MeasureName_y"].dropna()))
    head = [m for m in DEFAULT_MEASURES if m in present]
    return head + sorted(m for m in present if m not in head)


def sidebar_selector() -> Selection | None:
    """Root / cohort picker shared across pages"""
    st.sidebar.header("Experiment")
    root = st.sidebar.text_input(
        "Experiments root",
        value=st.session_state.get("root", str(DEFAULT_EXPLORER_ROOT)),
    )
    st.session_state["root"] = root

    if not (Path(root).is_dir() and C.has_measures(root)):
        st.sidebar.error("No `measures/` folder under this root.")
        return None

    st.sidebar.header("Cohort")
    region = st.sidebar.radio(
        "Region",
        list(REGION_LABELS),
        format_func=REGION_LABELS.get,
        horizontal=True,
        key="region",
        help="Which videos make the rows. The other region's metrics of the same "
        "visit are attached as prefixed columns (ONH_K, Macula_deltaCT …), "
        "median over its videos, so the two are compared without being pooled.",
    )
    studies = {"All": None} | {s.value.capitalize(): s for s in Study}
    study = studies[st.sidebar.selectbox("Study", list(studies))]
    exclude_qc = st.sidebar.checkbox(
        "Exclude QC-rejected cases",
        value=True,
        help=f"Drops the {len(load_excluded_cases())} cases flagged in the gif viewer's errors.json.",
    )
    excluded_videos = _exclusion_list_input()
    iop = st.sidebar.selectbox(
        "IOP instrument", ["Pascal IOP", "Goldman IOP", "ORA IOPcc"], index=0
    )
    min_dct = st.sidebar.number_input(
        "Min ΔCT (µm)",
        min_value=0.0,
        max_value=10.0,
        value=0.0,
        step=0.25,
        key="min_delta_ct_um",
        help="Drops videos whose median ΔCT is below this floor, and blanks the "
        "paired region's metrics where its ΔCT is. Sub-pixel ΔCT (one Spectralis "
        "axial pixel ≈ 3.9 µm) makes K blow up: every K more than 4 SD high "
        "sits under 0.9 µm.",
    )
    return Selection(
        root, iop, study, exclude_qc, region, excluded_videos, float(min_dct)
    )


def _exclusion_list_input() -> frozenset[str]:
    """Optional CSV of videos to drop, one per row."""
    path = st.sidebar.text_input(
        "Exclusion list (CSV)",
        value=st.session_state.get("exclusion_csv", ""),
        placeholder="/path/to/excluded_videos.csv",
        help="One video per row, e.g. `<PatientId>/<yyyy-mm-dd>/Deformation/OS`. "
        "Uses the `video` column if there is one, else the first column. "
        "Re-read on every rerun, so edits to the file apply immediately.",
    ).strip()
    st.session_state["exclusion_csv"] = path
    if not path:
        return frozenset()
    if not Path(path).is_file():
        st.sidebar.error("Exclusion list not found.")
        return frozenset()
    try:
        videos = load_video_list(path)
    except Exception as e:
        st.sidebar.error(f"Could not read the exclusion list: {e}")
        return frozenset()
    st.sidebar.caption(f"{len(videos)} videos excluded by the list.")
    return videos


def require_selection() -> Selection:
    """Run the selector and stop the page if no valid root is chosen."""
    sel = sidebar_selector()
    if sel is None:
        st.warning("Pick a valid experiments root in the sidebar to continue.")
        st.stop()
    return sel


def show_regression(
    df: pd.DataFrame,
    x: str,
    y: str,
    *,
    x_label: str | None = None,
    y_label: str | None = None,
    color: str | None = None,
    logx: bool = False,
    logy: bool = False,
    height: int = 620,
    hover: Sequence[str] = HOVER_IDS,
    show_stats: bool = True,
) -> None:
    """OLS scatter whose N / r / ρ / slope describe the points *currently shown*."""
    if C.regression_stats(df, x, y).get("n", 0) < 3:
        st.warning(f"Not enough finite points to regress {y} on {x} (need ≥ 3).")
        return

    fig = px.scatter(
        df,
        x=x,
        y=y,
        color=color,
        hover_data=[c for c in hover if c in df.columns],
        labels={x: x_label or x, y: y_label or y},
        log_x=logx,
        log_y=logy,
        opacity=0.6,
        template="plotly_white",
    )
    # Empty on arrival: the browser fills both from whatever the legend shows.
    fig.add_scatter(
        x=[],
        y=[],
        mode="lines",
        name="OLS",
        meta={"role": "fit"},
        line=dict(color="#2b2b2b", width=2),
        hoverinfo="skip",
        showlegend=False,
    )
    if show_stats:
        fig.add_annotation(
            name="live-stats",
            text="",
            xref="paper",
            yref="paper",
            x=0.012,
            y=0.988,
            xanchor="left",
            yanchor="top",
            align="left",
            showarrow=False,
            bgcolor="rgba(255,255,255,0.88)",
            bordercolor="rgba(0,0,0,0.22)",
            borderwidth=1,
            borderpad=7,
            font=dict(size=12, family="ui-monospace, SFMono-Regular, Menlo, monospace"),
        )
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10))

    div_id = (
        "reg-"
        + hashlib.md5(f"{x}|{y}|{color}|{logx}|{logy}|{len(df)}".encode()).hexdigest()[
            :12
        ]
    )
    opts = json.dumps({"logx": bool(logx), "showStats": bool(show_stats)})
    config = json.dumps({"responsive": True, "displaylogo": False})
    components.html(
        f"""
<div id="{div_id}" style="width:100%;height:{height}px;"></div>
<script src="{_PLOTLY_JS}" charset="utf-8"></script>
<script>{_LIVE_STATS_JS}</script>
<script>
if (window.Plotly) {{
  initLiveRegression("{div_id}", {pio.to_json(fig)}, {config}, {opts});
}} else {{
  document.getElementById("{div_id}").innerHTML =
    "<p style='font:13px system-ui;color:#b00'>plotly.js could not be loaded "
    + "from the CDN — this chart needs network access.</p>";
}}
</script>
""",
        height=height + 12,
        scrolling=False,
    )


def show_box(
    df: pd.DataFrame,
    value: str,
    group: str,
    *,
    logy: bool = False,
    height: int = 520,
) -> None:
    """Box plot of ``value`` by ``group``, annotated with the per-group N."""
    d = df.dropna(subset=[value, group])
    if d.empty:
        st.warning(f"No rows with both {value} and {group}.")
        return
    counts = d.groupby(group)[value].count()
    fig = px.box(
        d,
        x=group,
        y=value,
        points="outliers",
        color=group,
        log_y=logy,
        hover_data=[c for c in HOVER_IDS if c in d.columns],
    )
    fig.update_layout(
        height=height,
        showlegend=False,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title=f"{group}  ({', '.join(f'{k}: N={v}' for k, v in counts.items())})",
    )
    st.plotly_chart(fig, width="stretch")
