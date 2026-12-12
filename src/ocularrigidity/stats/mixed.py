"""Linear mixed model: which inputs carry the target once the patient is accounted for."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from ocularrigidity.stats.inference import fdr_qvalues


@dataclass
class MixedResult:
    """Fixed-effect table, variance decomposition and fit diagnostics."""

    table: pd.DataFrame
    n: int
    n_patients: int
    n_eyes: int | None
    var_patient: float
    var_eye: float | None
    var_resid: float
    r2_marginal: float
    r2_conditional: float
    converged: bool
    messages: list[str] = field(default_factory=list)
    summary: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def icc_patient(self) -> float:
        """Share of the non-fixed variance that sits between patients."""
        total = self.var_patient + (self.var_eye or 0.0) + self.var_resid
        return self.var_patient / total if total > 0 else np.nan


def vif(X: pd.DataFrame) -> pd.Series:
    """Variance inflation factor of each column against the others."""
    if X.shape[1] < 2:
        return pd.Series(1.0, index=X.columns)
    corr = np.corrcoef(X.to_numpy(dtype=float), rowvar=False)
    return pd.Series(np.diag(np.linalg.pinv(corr)), index=X.columns)


def between_within(X: pd.DataFrame, cluster: pd.Series) -> pd.DataFrame:
    """Each column split into its cluster mean and the deviation from that mean."""
    means = X.groupby(cluster.to_numpy()).transform("mean")
    out = {}
    for c in X.columns:
        out[f"{c} (between)"] = means[c]
        out[f"{c} (within)"] = X[c] - means[c]
    return pd.DataFrame(out, index=X.index)


def fit_mixed(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    eye: pd.Series | None = None,
    *,
    standardize: bool = True,
    lrt: bool = True,
    split_by: pd.Series | None = None,
) -> MixedResult:
    """``y ~ X`` with a random intercept per patient, and per eye within patient.

    Complete cases only. With ``standardize`` each β is the change in ``y`` per
    one SD of its input, so the inputs compare on one scale. ``lrt`` adds a
    likelihood-ratio p-value per input (ML refits without it), steadier than the
    Wald test when patients are few. q-values are BH across the inputs given.

    ``split_by`` (one label per row, e.g. the eye) replaces each input by its
    cluster mean (*between*) and the row's deviation from it (*within*), both on
    the scale of the original input, so the two βs compare directly.
    """
    X = X.astype(float)
    if standardize:
        X = (X - X.mean()) / X.std(ddof=0)
    if split_by is not None:
        X = between_within(X, split_by)
    inputs = list(X.columns)
    names = {c: f"x{i}" for i, c in enumerate(inputs)}
    d = X.rename(columns=names)
    sd = d.std(ddof=0)
    constant = [inputs[i] for i, s in enumerate(sd) if not s > 0]
    if constant:
        raise ValueError(f"No variation in {', '.join(constant)}")
    d["y"] = y.astype(float).to_numpy()
    d["g"] = groups.astype(str).to_numpy()

    vc = None
    n_eyes = None
    if eye is not None:
        d["eye"] = eye.astype(str).to_numpy()
        n_eyes = int(d.groupby(["g", "eye"]).ngroups)
        if n_eyes > d["g"].nunique():
            vc = {"eye": "0 + C(eye)"}

    def _fit(cols: list[str], reml: bool):
        formula = "y ~ " + (" + ".join(cols) if cols else "1")
        model = smf.mixedlm(formula, d, groups="g", re_formula="1", vc_formula=vc)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = model.fit(reml=reml, method=["lbfgs", "powell", "nm"])
        return res, [str(w.message) for w in caught]

    xs = list(names.values())
    res, messages = _fit(xs, reml=True)

    fe = res.fe_params
    ci = res.conf_int().loc[xs]
    table = pd.DataFrame(
        {
            "beta": fe[xs].to_numpy(),
            "se": res.bse_fe[xs].to_numpy(),
            "ci_low": ci.iloc[:, 0].to_numpy(),
            "ci_high": ci.iloc[:, 1].to_numpy(),
            "p": res.pvalues[xs].to_numpy(),
        },
        index=pd.Index(inputs, name="input"),
    )

    if lrt:
        full, _ = _fit(xs, reml=False)
        p_lrt = []
        for x in xs:
            reduced, _ = _fit([c for c in xs if c != x], reml=False)
            stat = max(0.0, 2 * (full.llf - reduced.llf))
            p_lrt.append(float(stats.chi2.sf(stat, 1)))
        table["p_lrt"] = p_lrt
    p_ref = table["p_lrt"] if lrt else table["p"]
    table["q"] = fdr_qvalues(p_ref.to_numpy())
    table["vif"] = vif(d[xs]).to_numpy()

    var_patient = float(res.cov_re.iloc[0, 0])
    var_eye = float(res.vcomp[0]) if vc else None
    var_resid = float(res.scale)
    var_fixed = float(np.var(res.model.exog @ fe.to_numpy()))
    var_random = var_patient + (var_eye or 0.0)
    total = var_fixed + var_random + var_resid

    return MixedResult(
        table=table,
        n=len(d),
        n_patients=int(d["g"].nunique()),
        n_eyes=n_eyes,
        var_patient=var_patient,
        var_eye=var_eye,
        var_resid=var_resid,
        r2_marginal=var_fixed / total if total > 0 else np.nan,
        r2_conditional=(var_fixed + var_random) / total if total > 0 else np.nan,
        converged=bool(res.converged),
        messages=list(dict.fromkeys(messages)),
        summary=res.summary().tables[1].rename(
            index={v: k for k, v in names.items()}
        ),
    )

