"""Shared helpers: labelled I/O, restricted cubic splines, a proportional-odds
model with robust (sandwich) covariance, Rubin's rules, E-values."""
import json
import sys

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import expit

import config as C

try:  # Korean column names / the em dash must not crash a cp949 console
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


# ------------------------------------------------------------------ I/O ----
def out_path(name):
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    return C.OUT_DIR / f"{C.PREFIX}{name}"


def save_csv(df, name, index=False):
    """Write a CSV under OUT_DIR; synthetic runs get a filename prefix and a
    DATA_LABEL column so the label survives copy-paste into other files."""
    df = df.reset_index() if index else df.copy()
    if C.IS_SYNTHETIC:
        df.insert(0, "DATA_LABEL", C.LABEL)
    p = out_path(name)
    df.to_csv(p, index=False, encoding="utf-8-sig")
    return p


def read_out(name, **kw):
    df = pd.read_csv(out_path(name), encoding="utf-8-sig", **kw)
    return df.drop(columns=[c for c in ["DATA_LABEL"] if c in df.columns])


def save_json(obj, name):
    obj = dict(obj)
    if C.IS_SYNTHETIC:
        obj = {"DATA_LABEL": C.LABEL, **obj}
    out_path(name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def read_json(name):
    return json.loads(out_path(name).read_text(encoding="utf-8"))


def read_hrs(table, usecols=None):
    """Read and concatenate every export file of one HRS table
    (file names look like dt_<id>_<table>_<nrows>.csv; UTF-8 with BOM)."""
    files = sorted(C.DATA_DIR.glob(f"*_{table}_*.csv"))
    if not files:
        raise FileNotFoundError(f"No file matching *_{table}_*.csv in {C.DATA_DIR}")
    parts = [pd.read_csv(f, encoding="utf-8-sig", dtype=str,
                         usecols=(lambda c: c in usecols) if usecols else None) for f in files]
    return pd.concat(parts, ignore_index=True)


def first_time(df, cols):
    """Parse the first usable column in `cols` as datetime. Returns (series,
    has_time_of_day) so that callers know when only calendar dates exist."""
    for c in cols:
        if c in df.columns:
            t = pd.to_datetime(df[c], errors="coerce")
            if t.notna().any():
                has_time = bool(((t.dt.hour != 0) | (t.dt.minute != 0)).any())
                return t, has_time
    return pd.Series(pd.NaT, index=df.index), False


# ------------------------------------------------------- oxygenation ----
def pao2_from_spo2(spo2_pct):
    """Impute PaO2 (mmHg) from SpO2 (%), nonlinear.

    Equation (Ellis' inversion of the Severinghaus oxyhaemoglobin dissociation
    equation, the form used for "nonlinear imputation" of PaO2/FiO2):
        S  = SpO2 as a fraction,  A = 11700 / (1/S - 1),  B = sqrt(50^3 + A^2)
        PaO2 = cbrt(A + B) + cbrt(A - B)
    Only applied for SpO2 <= 96 % (SAP 6, Brown 2016); above that the curve is flat.
    *** VERIFY AGAINST THE PAPER before submission. *** Note: Rice et al. 2007
    (Chest 132:410) published the LINEAR relation S/F = 64 + 0.84 x P/F; the
    nonlinear method is Brown et al. 2016 (Chest 150:307), who used SpO2 <= 96 %.
    The SAP says "published nonlinear relation" with SpO2 <= 97 %; the citation
    and the threshold must be reconciled (README, ambiguities)."""
    s = np.asarray(spo2_pct, float) / 100.0
    s = np.where((s > 0) & (s <= 0.96), s, np.nan)   # Brown 2016 used SpO2 <= 96 %
    a = 11700.0 / (1.0 / s - 1.0)
    b = np.sqrt(50.0 ** 3 + a ** 2)
    return np.cbrt(a + b) + np.cbrt(a - b)


def pf_from_sf_rice_linear(sf):
    """Rice 2007 linear alternative: S/F = 64 + 0.84 * P/F (VERIFY). Not used by default."""
    return (np.asarray(sf, float) - 64.0) / 0.84


# ----------------------------------------------------------- splines ----
def rcs_knots(x, pctl=C.RCS_KNOT_PCTL):
    return np.nanpercentile(np.asarray(x, float), pctl)


def rcs(x, knots):
    """Restricted cubic spline basis (Harrell's parameterisation): returns the
    linear term plus k-2 nonlinear terms, scaled by (t_k - t_1)^2."""
    x = np.asarray(x, float)
    t = np.asarray(knots, float)
    k = len(t)
    p3 = lambda u: np.clip(u, 0, None) ** 3
    cols = [x]
    for j in range(k - 2):
        cols.append((p3(x - t[j]) - p3(x - t[k - 2]) * (t[k - 1] - t[j]) / (t[k - 1] - t[k - 2])
                     + p3(x - t[k - 1]) * (t[k - 2] - t[j]) / (t[k - 1] - t[k - 2])) / (t[k - 1] - t[0]) ** 2)
    return np.column_stack(cols)


# ------------------------------------------- proportional-odds model ----
class POFit:
    """Cumulative-logit (proportional-odds) model, P(Y <= j) = expit(a_j - x'b),
    so exp(b) > 1 means higher Y (more ventilator-free days). Maximum likelihood
    with analytic gradient; Huber-White sandwich covariance; optional weights.
    Thresholds are parameterised as a_1, log(a_2 - a_1), ... to stay ordered."""

    def __init__(self, y, X, weights=None, start=None, cov=True):
        y = np.asarray(y)
        self.levels, self.code = np.unique(y, return_inverse=True)
        self.X = np.asarray(X, float)
        self.n, self.p = self.X.shape
        self.K = len(self.levels)
        self.w = np.ones(self.n) if weights is None else np.asarray(weights, float)
        self._fit(start, cov)

    def _alpha(self, th):
        return np.concatenate([[th[0]], th[0] + np.cumsum(np.exp(th[1:]))])

    def _parts(self, par):
        th, b = par[: self.K - 1], par[self.K - 1:]
        a = np.concatenate([[-np.inf], self._alpha(th), [np.inf]])
        eta = self.X @ b
        Fu, Fl = expit(a[self.code + 1] - eta), expit(a[self.code] - eta)
        return a, Fu, Fl, np.clip(Fu - Fl, 1e-300, None)

    def _scores(self, par):
        """Per-observation score matrix of the log-likelihood (n x n_par)."""
        th = par[: self.K - 1]
        a, Fu, Fl, pr = self._parts(par)
        fu, fl = Fu * (1 - Fu), Fl * (1 - Fl)
        S = np.zeros((self.n, len(par)))
        S[:, self.K - 1:] = (-(fu - fl) / pr)[:, None] * self.X
        dA = np.zeros((self.n, self.K - 1))            # d loglik / d alpha_j
        idx = np.arange(self.n)
        up, lo = self.code < self.K - 1, self.code > 0
        dA[idx[up], self.code[up]] += (fu / pr)[up]
        dA[idx[lo], self.code[lo] - 1] -= (fl / pr)[lo]
        # chain rule: alpha_j = th_0 + sum_{m<=j, m>=1} exp(th_m)
        rev = np.cumsum(dA[:, ::-1], axis=1)[:, ::-1]  # sum over j >= m
        S[:, 0] = rev[:, 0]
        if self.K > 2:
            S[:, 1: self.K - 1] = rev[:, 1:] * np.exp(th[1:])[None, :]
        return S

    def _nll(self, par):
        *_, pr = self._parts(par)
        return -np.sum(self.w * np.log(pr)), -(self.w[:, None] * self._scores(par)).sum(0)

    def _fit(self, start=None, cov=True):
        cum = np.cumsum(np.bincount(self.code, weights=self.w))[:-1] / self.w.sum()
        a0 = np.log(np.clip(cum, 1e-6, 1 - 1e-6) / (1 - np.clip(cum, 1e-6, 1 - 1e-6)))
        a0 = np.maximum.accumulate(a0 + np.arange(len(a0)) * 1e-4)
        th0 = np.concatenate([[a0[0]], np.log(np.clip(np.diff(a0), 1e-4, None))])
        x0 = np.concatenate([th0, np.zeros(self.p)])
        if start is not None and len(start) == len(x0):       # warm start (same outcome levels)
            x0 = np.asarray(start, float)
        res = optimize.minimize(self._nll, x0, jac=True,
                                method="L-BFGS-B", options={"maxiter": 3000, "maxfun": 20000})
        self.par, self.converged = res.x, bool(res.success)
        self.beta = res.x[self.K - 1:]
        if not cov:                                            # bootstrap refits need no covariance
            return
        npar, eps = len(res.x), 1e-5
        H = np.zeros((npar, npar))
        for i in range(npar):                           # Hessian by central differences of the gradient
            d = np.zeros(npar); d[i] = eps
            H[:, i] = (self._nll(res.x + d)[1] - self._nll(res.x - d)[1]) / (2 * eps)
        Hinv = np.linalg.pinv((H + H.T) / 2)
        S = self._scores(res.x) * self.w[:, None]
        self.cov_full = Hinv @ (S.T @ S) @ Hinv         # sandwich
        self.beta = res.x[self.K - 1:]
        self.cov = self.cov_full[self.K - 1:, self.K - 1:]

    def probs(self, Xnew, par=None):
        """Category probabilities (n_new x K) at new covariate rows."""
        par = self.par if par is None else par
        a = np.concatenate([[-np.inf], self._alpha(par[: self.K - 1]), [np.inf]])
        cdf = expit(a[None, :] - (np.asarray(Xnew, float) @ par[self.K - 1:])[:, None])
        return np.diff(cdf, axis=1)


# ------------------------------------------------------ Rubin's rules ----
def rubin(est_list, cov_list):
    """Pool m estimates (vectors) and covariance matrices. Returns (qbar, T, B, W)."""
    Q = np.array(est_list, float)
    m = len(Q)
    qbar, W = Q.mean(0), np.mean(cov_list, axis=0)
    B = np.atleast_2d(np.cov(Q.T)) if m > 1 else np.zeros_like(W)
    return qbar, W + (1 + 1 / m) * B, B, W


def contrast(qbar, T, L, level=0.95):
    """Linear contrast L'q with normal-approximation CI and P value."""
    L = np.asarray(L, float)
    est, se = float(L @ qbar), float(np.sqrt(L @ T @ L))
    z = est / se if se > 0 else np.nan
    q = stats.norm.ppf(0.5 + level / 2)
    return est, est - q * se, est + q * se, float(2 * stats.norm.sf(abs(z)))


# ------------------------------------------------ equivalence verdict ----
V_EQUIV = "no clinically important difference by source"
V_DIFF = "the association differs by source"
V_INCON = "inconclusive"


def verdict(ci90, ci95, margin, null=0.0):
    """Three-way rule of SAP 8 (Equivalence). `margin` is a half-width (symmetric
    about 0) or a (low, high) pair, e.g. (0.80, 1.25) for ratios with null = 1.
      90 % CI entirely within the margin -> V_EQUIV   (two one-sided tests, alpha 0.05 each)
      95 % CI excluding the null         -> V_DIFF
      otherwise                          -> V_INCON
    The SAP does not say which wins when BOTH hold (a small but non-zero
    difference estimated precisely); the rules are applied in the order listed,
    so V_EQUIV is returned and the second element flags the overlap."""
    lo_m, hi_m = (-margin, margin) if np.isscalar(margin) else margin
    inside = (ci90[0] > lo_m) and (ci90[1] < hi_m)
    excludes = (ci95[0] > null) or (ci95[1] < null)
    if not all(np.isfinite([*ci90, *ci95])):
        return V_INCON, False
    return (V_EQUIV if inside else V_DIFF if excludes else V_INCON), bool(inside and excludes)


def wald_mi(est_list, cov_list, idx):
    """Joint Wald test of the parameters `idx` across imputations: the D1
    statistic of Li, Raghunathan & Rubin (1991); with m = 1 the ordinary
    chi-square Wald test. Returns (statistic, df1, df2, p)."""
    idx = np.asarray(idx)
    Q = np.array([e[idx] for e in est_list])
    U = [c[np.ix_(idx, idx)] for c in cov_list]
    m, k = len(Q), len(idx)
    qbar, W = Q.mean(0), np.mean(U, axis=0)
    Winv = np.linalg.pinv(W)
    if m == 1:
        w = float(qbar @ Winv @ qbar)
        return w, k, np.inf, float(stats.chi2.sf(w, k))
    B = np.atleast_2d(np.cov(Q.T))
    r = (1 + 1 / m) * np.trace(B @ Winv) / k
    d1 = float(qbar @ Winv @ qbar) / (k * (1 + r))
    t = k * (m - 1)
    r = max(r, 1e-10)
    nu = 4 + (t - 4) * (1 + (1 - 2 / t) / r) ** 2 if t > 4 else t * (1 + 1 / k) * (1 + 1 / r) ** 2 / 2
    return d1, k, nu, float(stats.f.sf(d1, k, nu))


# ------------------------------------------------------------ E-value ----
def evalue_or(or_, lo, hi, common=True):
    """E-value for an odds ratio (VanderWeele & Ding 2017). For a common outcome
    the OR is first converted with RR ~ sqrt(OR). Returns (E for the point
    estimate, E for the confidence limit closer to the null)."""
    f = (lambda v: np.sqrt(v)) if common else (lambda v: v)
    rr, l, h = f(or_), f(lo), f(hi)
    e = lambda v: (lambda u: u + np.sqrt(u * (u - 1)))(v if v >= 1 else 1 / v)
    e_ci = 1.0 if l <= 1 <= h else e(l if rr > 1 else h)
    return float(e(rr)), float(e_ci)


def smd(x, g):
    """Standardised mean difference of x between the two (or max pairwise among
    more) groups in g; x numeric (binary coded 0/1 is fine)."""
    x, g = np.asarray(x, float), np.asarray(g)
    lv = [v for v in pd.unique(g) if pd.notna(v)]
    best = np.nan
    for i in range(len(lv)):
        for j in range(i + 1, len(lv)):
            a, b = x[g == lv[i]], x[g == lv[j]]
            s = np.sqrt((np.nanvar(a, ddof=1) + np.nanvar(b, ddof=1)) / 2)
            d = abs(np.nanmean(a) - np.nanmean(b)) / s if s > 0 else 0.0
            best = np.nanmax([best, d])
    return best
