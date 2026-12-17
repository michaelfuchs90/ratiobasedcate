"""
Meta-Learners for Ratio-Based CATE Estimation
=============================================
τ(x) = E[Y|W=1,X] / E[Y|W=0,X]
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import lightgbm as lgb
from scipy.special import expit, logit
from abc import ABC, abstractmethod


# Single-threaded: the benchmark parallelises over seeds instead.
LGBM_PARAMS = dict(verbose=-1, n_jobs=1)

# Underflow guard
EPS = 1e-10
EPS_BOUNDS = (EPS, 1 - EPS)


def clip(x: np.ndarray, bounds: tuple) -> np.ndarray:
    return np.clip(x, bounds[0], bounds[1])


def _from_scale(pred: np.ndarray, scale: str) -> np.ndarray:
    return np.exp(pred) if scale == 'log' else pred


def _clf(params, rs):
    """LightGBM classifier: defaults (LGBM_PARAMS) overridden by ``params``."""
    return lgb.LGBMClassifier(**{**LGBM_PARAMS, **(params or {})}, random_state=rs)


def _reg(params, rs):
    return lgb.LGBMRegressor(**{**LGBM_PARAMS, **(params or {})}, random_state=rs)


def _e_hat(propensity, idx, Xtr, Wtr, Xte, rs, params=None):
    """Design e on rows idx if given, else a LightGBM ê (default or ``params``)."""
    if propensity is not None:
        return np.asarray(propensity)[idx]
    return _clf(params, rs).fit(Xtr, Wtr).predict_proba(Xte)[:, 1]


class Stage2Mixin:
    """Learners whose last step regresses a target built from (cross-fitted) nuisances.
    ``stage1`` -> {role: (rows, target, weight)}; ``fit`` = stage1 + one LightGBM
    regressor per role, with ``<role>_params`` (tuned in tune.py on CV weighted MSE)."""

    def fit(self, X, W, Y, propensity=None, **kw):
        roles = {r: kw.pop(f'{r}_params', None) for r in self.ROLES}
        self._models = {}
        for role, (rows, y, w) in self.stage1(X, W, Y, propensity, **kw).items():
            Xr = X if rows is None else X[rows]
            self._models[role] = _reg(roles[role], self.random_state).fit(Xr, y, sample_weight=w)
        return self


class BaseLearner(ABC):
    """Ratio learners implement ``predict_ratio_cate``, difference learners
    ``predict_difference_cate``; the other one returns None."""

    @abstractmethod
    def fit(self, X: pd.DataFrame, W: np.ndarray, Y: np.ndarray,
            propensity: np.ndarray = None) -> 'BaseLearner':
        pass

    def predict_ratio_cate(self, X: pd.DataFrame, propensity: np.ndarray = None) -> np.ndarray:
        return None

    def predict_difference_cate(self, X: pd.DataFrame, propensity: np.ndarray = None) -> np.ndarray:
        return None


class SLearner(BaseLearner):
    """One outcome model with W as a feature; τ = μ̂(x, 1) / μ̂(x, 0)."""

    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, W, Y, propensity=None, lgbm_params: dict = None):
        params = {**LGBM_PARAMS, **(lgbm_params or {})}
        X = X.copy()
        X['_W'] = W
        self._model = lgb.LGBMClassifier(**params, random_state=self.random_state).fit(X, Y)
        return self

    def predict_ratio_cate(self, X, propensity=None):
        X1, X0 = X.copy(), X.copy()
        X1['_W'], X0['_W'] = 1, 0
        mu1 = clip(self._model.predict_proba(X1)[:, 1], EPS_BOUNDS)
        mu0 = clip(self._model.predict_proba(X0)[:, 1], EPS_BOUNDS)
        return mu1 / mu0


class TLearner(BaseLearner):
    """One outcome model per arm; τ = μ̂₁(x) / μ̂₀(x)."""

    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, W, Y, propensity=None, m1_params: dict = None, m0_params: dict = None):
        p1, p0 = {**LGBM_PARAMS, **(m1_params or {})}, {**LGBM_PARAMS, **(m0_params or {})}
        self._m1 = lgb.LGBMClassifier(**p1, random_state=self.random_state).fit(X[W == 1], Y[W == 1])
        self._m0 = lgb.LGBMClassifier(**p0, random_state=self.random_state).fit(X[W == 0], Y[W == 0])
        return self

    def predict_ratio_cate(self, X, propensity=None):
        mu1 = clip(self._m1.predict_proba(X)[:, 1], EPS_BOUNDS)
        mu0 = clip(self._m0.predict_proba(X)[:, 1], EPS_BOUNDS)
        return mu1 / mu0


class QLearner(BaseLearner):
    """τ = p/(1-p) · (1-e)/e with p = P(W=1 | X, Y=1) fitted on the converters
    and e = P(W=1 | X) fitted on all units."""

    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, W, Y, propensity=None, lgbm_params: dict = None, e_lgbm_params: dict = None):
        p_params = {**LGBM_PARAMS, **(lgbm_params or {})}
        e_params = {**LGBM_PARAMS, **(e_lgbm_params or {})}
        self._e_model = lgb.LGBMClassifier(**e_params, random_state=self.random_state).fit(X, W)
        self._p_model = lgb.LGBMClassifier(**p_params, random_state=self.random_state).fit(X[Y == 1], W[Y == 1])
        return self

    def predict_ratio_cate(self, X, propensity=None):
        # Estimated e even on RCTs: it absorbs the realised imbalance that p̂ picks up.
        e = clip(self._e_model.predict_proba(X)[:, 1], EPS_BOUNDS)
        p = clip(self._p_model.predict_proba(X)[:, 1], EPS_BOUNDS)
        return (p / (1 - p)) * ((1 - e) / e)


class QSimpleLearner(BaseLearner):
    """Q-Learner with a known constant propensity e (randomized data)."""

    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, W, Y, propensity=None, lgbm_params: dict = None):
        if propensity is None:
            raise ValueError("QSimpleLearner requires known propensity (designed for RCTs)")
        distinct = np.unique(propensity)
        if len(distinct) != 1:
            raise ValueError(f"QSimpleLearner requires a constant propensity, got {len(distinct)} distinct values.")
        self._e = float(distinct[0])
        params = {**LGBM_PARAMS, **(lgbm_params or {})}
        self._p_model = lgb.LGBMClassifier(**params, random_state=self.random_state).fit(X[Y == 1], W[Y == 1])
        return self

    def predict_ratio_cate(self, X, propensity=None):
        p = clip(self._p_model.predict_proba(X)[:, 1], EPS_BOUNDS)
        return (p / (1 - p)) * ((1 - self._e) / self._e)


class DRBaseLearner(Stage2Mixin, BaseLearner):
    """DR-S / DR-T: cross-fitted μ̂₁, μ̂₀, ê, then L2 regression of the ratio
    pseudo-outcome (``scale`` 'direct' or 'log')."""
    ROLES = ('final',)

    def __init__(self, scale='log', n_splits=5, random_state=42):
        self.scale = scale
        self.n_splits = n_splits
        self.random_state = random_state

    def stage1(self, X, W, Y, propensity=None, e_params=None, **outcome_params):
        n = len(Y)
        mu1_cf, mu0_cf, e_cf = np.zeros(n), np.zeros(n), np.zeros(n)

        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        for tr, te in kf.split(X):
            Xtr, Xte, Wtr, Ytr = X.iloc[tr], X.iloc[te], W[tr], Y[tr]
            mu1_cf[te], mu0_cf[te] = self._fit_outcome_models(Xtr, Xte, Wtr, Ytr, **outcome_params)
            e_cf[te] = _e_hat(propensity, te, Xtr, Wtr, Xte, self.random_state, e_params)

        mu1_cf = clip(mu1_cf, EPS_BOUNDS)
        mu0_cf = clip(mu0_cf, EPS_BOUNDS)
        e_cf = clip(e_cf, EPS_BOUNDS)
        return {'final': (None, self._pseudo(W, Y, mu1_cf, mu0_cf, e_cf), None)}

    def _pseudo(self, W, Y, mu1, mu0, e):
        if self.scale == 'log':
            # Γ = log(μ₁) - log(μ₀) + W(Y-μ₁)/(e·μ₁) - (1-W)(Y-μ₀)/((1-e)·μ₀)
            r1 = W * (Y - mu1) / (e * mu1)
            r0 = (1 - W) * (Y - mu0) / ((1 - e) * mu0)
            return np.log(mu1) - np.log(mu0) + r1 - r0
        # Γ = τ̂ + W(Y-μ₁)/(e·μ₀) - τ̂·(1-W)(Y-μ₀)/((1-e)·μ₀)
        tau = mu1 / mu0
        a1 = W * (Y - mu1) / (e * mu0)
        a0 = tau * (1 - W) * (Y - mu0) / ((1 - e) * mu0)
        return tau + a1 - a0

    def predict_ratio_cate(self, X, propensity=None):
        return _from_scale(self._models['final'].predict(X), self.scale)

    def _fit_outcome_models(self, Xtr, Xte, Wtr, Ytr, **params):
        raise NotImplementedError("Subclasses must implement _fit_outcome_models")


class DRTLearner(DRBaseLearner):
    """DR with T-Learner outcome models."""

    def _fit_outcome_models(self, Xtr, Xte, Wtr, Ytr, m1_params=None, m0_params=None):
        m1 = _clf(m1_params, self.random_state)
        m0 = _clf(m0_params, self.random_state)
        mu1 = m1.fit(Xtr[Wtr == 1], Ytr[Wtr == 1]).predict_proba(Xte)[:, 1]
        mu0 = m0.fit(Xtr[Wtr == 0], Ytr[Wtr == 0]).predict_proba(Xte)[:, 1]
        return mu1, mu0


class DRSLearner(DRBaseLearner):
    """DR with an S-Learner outcome model."""

    def _fit_outcome_models(self, Xtr, Xte, Wtr, Ytr, s_params=None):
        Xtr_aug = Xtr.copy()
        Xtr_aug['_W'] = Wtr
        model = _clf(s_params, self.random_state).fit(Xtr_aug, Ytr)
        Xte_1, Xte_0 = Xte.copy(), Xte.copy()
        Xte_1['_W'], Xte_0['_W'] = 1, 0
        return model.predict_proba(Xte_1)[:, 1], model.predict_proba(Xte_0)[:, 1]


class DRQLearner(Stage2Mixin, BaseLearner):
    """DR-Q (paper eq:dr-q, eq:dr-q-log): cross-fitted p̂, m̂ = P(Y=1 | X), ê,
    then L2 regression of the pseudo-outcome."""
    ROLES = ('final',)

    def __init__(self, scale='log', n_splits=5, random_state=42):
        self.scale = scale
        self.n_splits = n_splits
        self.random_state = random_state

    def stage1(self, X, W, Y, propensity=None, p_params=None, m_params=None, e_params=None):
        n = len(Y)
        p_cf, m_cf, e_cf = np.zeros(n), np.zeros(n), np.zeros(n)
        rs = self.random_state

        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=rs)
        for tr, te in kf.split(X):
            Xtr, Xte, Wtr, Ytr = X.iloc[tr], X.iloc[te], W[tr], Y[tr]
            conv_tr = Ytr == 1
            p_cf[te] = _clf(p_params, rs).fit(Xtr[conv_tr], Wtr[conv_tr]).predict_proba(Xte)[:, 1]
            m_cf[te] = _clf(m_params, rs).fit(Xtr, Ytr).predict_proba(Xte)[:, 1]
            e_cf[te] = _e_hat(propensity, te, Xtr, Wtr, Xte, rs, e_params)

        p_cf = clip(p_cf, EPS_BOUNDS)
        m_cf = clip(m_cf, EPS_BOUNDS)
        e_cf = clip(e_cf, EPS_BOUNDS)
        return {'final': (None, self._pseudo(W, Y, p_cf, e_cf, m_cf), None)}

    def _pseudo(self, W, Y, p, e, m):
        if self.scale == 'log':
            # log τ = logit(p) - logit(e), plus the corrections of both logits
            log_tau = np.log(p) - np.log(1 - p) + np.log(1 - e) - np.log(e)
            ap = Y * (W - p) / (m * p * (1 - p))
            ae = (W - e) / (e * (1 - e))
            return log_tau + ap - ae
        # τ = A·B, A = p/(1-p), B = (1-e)/e; correction B·φ_A + A·φ_B
        A = p / (1 - p)
        B = (1 - e) / e
        phiA = Y * (W - p) / (m * (1 - p)**2)
        phiB = -(W - e) / (e**2)
        return A * B + (B * phiA + A * phiB)

    def predict_ratio_cate(self, X, propensity=None):
        return _from_scale(self._models['final'].predict(X), self.scale)


class DRQSimpleLearner(Stage2Mixin, BaseLearner):
    """DR-Q-Simple (paper eq:dr-q-simple): cross-fitted p̂ and known e, fitted
    on the converters only."""
    ROLES = ('final',)

    def __init__(self, scale='log', n_splits=5, random_state=42):
        self.scale, self.n_splits, self.random_state = scale, n_splits, random_state

    def stage1(self, X, W, Y, propensity=None, p_params=None):
        if propensity is None:
            raise ValueError("DRQSimpleLearner requires known propensity (designed for RCTs)")

        n = len(Y)
        converters = Y == 1
        p_cf = np.zeros(n)
        X_conv = X[converters].reset_index(drop=True)
        W_conv = W[converters]
        conv_indices = np.where(converters)[0]

        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        for tr, te in kf.split(X_conv):
            p_model = _clf(p_params, self.random_state)
            p_cf[conv_indices[te]] = p_model.fit(X_conv.iloc[tr], W_conv[tr]).predict_proba(X_conv.iloc[te])[:, 1]

        p_cf_conv = clip(p_cf[converters], EPS_BOUNDS)
        e_conv = clip(propensity[converters], EPS_BOUNDS)
        return {'final': (converters, self._pseudo(W_conv, p_cf_conv, e_conv), None)}

    def _pseudo(self, W, p, e):
        if self.scale == 'log':
            # Γ = logit(p) - logit(e) + (W - p) / (p(1-p))
            log_tau = np.log(p) - np.log(1 - p) + np.log(1 - e) - np.log(e)
            return log_tau + (W - p) / (p * (1 - p))
        # Γ = τ + (1-e)(W-p) / (e(1-p)²)
        tau_plugin = (p / (1 - p)) * ((1 - e) / e)
        return tau_plugin + (1 - e) * (W - p) / (e * (1 - p)**2)

    def predict_ratio_cate(self, X, propensity=None):
        return _from_scale(self._models['final'].predict(X), self.scale)


def _cosine_sieve(X: pd.DataFrame, k: int) -> np.ndarray:
    """Additive basis: 1; cos(jπx), j = 1..k, per min-max scaled numeric feature; the
    indicators (first level dropped) for categorical and two-valued features. NaN: own
    level resp. a missing indicator with cos terms set to 0."""
    cat = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
    num = X.drop(columns=cat)
    binary = [c for c in num.columns if num[c].nunique() <= 2]
    D = pd.get_dummies(X[cat + binary].astype('category'), drop_first=True, dummy_na=True,
                       dtype=float).to_numpy() if cat + binary else np.empty((len(X), 0))
    Z = num.drop(columns=binary).to_numpy(dtype=float)
    miss = np.isnan(Z)
    lo, hi = np.nanmin(Z, 0, initial=np.inf, where=~miss), np.nanmax(Z, 0, initial=-np.inf, where=~miss)
    span = hi - lo
    Z = np.where(miss, np.nan, (Z - lo) / np.where(span > 0, span, 1.0))
    D = np.hstack([D, miss[:, miss.any(0)].astype(float)])
    D = D[:, D.any(0)]  # drop empty columns (e.g. NaN level without NaN)
    cos = [np.nan_to_num(np.cos(j * np.pi * Z), nan=0.0) for j in range(1, k + 1)]
    return np.hstack([np.ones((len(Z), 1)), D] + cos)


def _offset_logreg(F, y, offset, w, ridge=1e-6, max_iter=50, tol=1e-10):
    """Weighted logistic regression with offset: Newton with step halving, tiny ridge."""
    w = w / w.sum()

    def obj(b):
        eta = offset + F @ b
        return np.sum(w * (np.logaddexp(0, eta) - y * eta)) + 0.5 * ridge * b @ b

    b = np.zeros(F.shape[1])
    for _ in range(max_iter):
        p = expit(offset + F @ b)
        H = (F * (w * p * (1 - p))[:, None]).T @ F + ridge * np.eye(len(b))
        step = np.linalg.solve(H, F.T @ (w * (p - y)) + ridge * b)
        t, f0 = 1.0, obj(b)
        while obj(b - t * step) > f0 and t > 1e-4:
            t /= 2
        b = b - t * step
        if np.abs(t * step).max() < tol:
            break
    return b


def _crr_risk(theta, a1, a0):
    """Mean CRR risk (paper eq. 3): (a₀+a₁)·log(1+e^θ) − a₁·θ."""
    return np.mean((a1 + a0) * np.logaddexp(0, theta) - a1 * theta)


def ep_folds(X, n_splits=5, random_state=42) -> list:
    return list(KFold(n_splits=n_splits, shuffle=True, random_state=random_state).split(X))


def ep_nuisances(X, W, Y, propensity, folds, rs, m1_params=None, m0_params=None, e_params=None):
    """Cross-fitted T-Learner μ̂₁, μ̂₀ and ê (design e if given), clipped."""
    n = len(Y)
    mu1, mu0, e = np.zeros(n), np.zeros(n), np.zeros(n)
    p1, p0 = {**LGBM_PARAMS, **(m1_params or {})}, {**LGBM_PARAMS, **(m0_params or {})}
    for tr, te in folds:
        Xtr, Xte, Wtr, Ytr = X.iloc[tr], X.iloc[te], W[tr], Y[tr]
        mu1[te] = lgb.LGBMClassifier(**p1, random_state=rs).fit(Xtr[Wtr == 1], Ytr[Wtr == 1]).predict_proba(Xte)[:, 1]
        mu0[te] = lgb.LGBMClassifier(**p0, random_state=rs).fit(Xtr[Wtr == 0], Ytr[Wtr == 0]).predict_proba(Xte)[:, 1]
        if propensity is not None:
            e[te] = np.asarray(propensity)[te]
        else:
            pe = {**LGBM_PARAMS, **(e_params or {})}
            e[te] = lgb.LGBMClassifier(**pe, random_state=rs).fit(Xtr, Wtr).predict_proba(Xte)[:, 1]
    return clip(mu1, EPS_BOUNDS), clip(mu0, EPS_BOUNDS), clip(e, EPS_BOUNDS)


def ep_debias(phi, W, Y, mu1, mu0, e):
    """Alg. 2, method 1; for the CRR H₁ = 1, H₂ = A. Returns (μ*₁, μ*₀)."""
    d = phi.shape[1]
    mu_obs = np.where(W == 1, mu1, mu0)
    beta = _offset_logreg(np.hstack([phi, W[:, None] * phi]), Y, logit(mu_obs),
                          np.where(W == 1, 1 / e, 1 / (1 - e)))
    b0, b1 = phi @ beta[:d], phi @ beta[d:]
    return expit(logit(mu1) + b0 + b1), expit(logit(mu0) + b0)


def ep_final_model(params=None, rs=42):
    return lgb.LGBMRegressor(**{**LGBM_PARAMS, **(params or {})}, objective='cross_entropy', random_state=rs)


def ep_cv_risk(X, W, Y, mu1, mu0, e, folds, k, params=None, rs=42, cache=None) -> float:
    """Cross-validated one-step CRR risk (Alg. 4, eq. 5) of sieve size k and final-stage
    ``params``; ``cache`` (dict) keeps the debiased μ* per (k, fold) across calls."""
    a1 = mu1 + W / e * (Y - mu1)  # one-step (AIPW) targets
    a0 = mu0 + (1 - W) / (1 - e) * (Y - mu0)
    cache = {} if cache is None else cache
    risk = 0.0
    for j, (tr, te) in enumerate(folds):
        if (k, j) not in cache:
            phi = _cosine_sieve(X.iloc[tr], k)
            m1s, m0s = ep_debias(phi, W[tr], Y[tr], mu1[tr], mu0[tr], e[tr])
            cache[k, j] = (m1s / (m1s + m0s)).astype(np.float32), (m1s + m0s).astype(np.float32)
        q, w = cache[k, j]
        f = ep_final_model(params, rs).fit(X.iloc[tr], q, sample_weight=w)
        theta = logit(clip(f.predict(X.iloc[te]), EPS_BOUNDS))
        risk += _crr_risk(theta, a1[te], a0[te]) * len(te) / len(Y)
    return risk


class EPLearner(BaseLearner):
    """EP-Learner for the log-CRR (van der Laan, Carone & Luedtke 2024, Alg. 2-4, Ex. 2):
    cross-fitted T-Learner μ̂ₐ and ê; sieve debiasing μ̂ₐ -> μ*ₐ (logistic regression of Y on
    [φ, Aφ], offset logit μ̂(A,X), weight 1/π̂(A|X)); then a weighted logistic regression with
    label μ*₁/(μ*₀+μ*₁), weight μ*₀+μ*₁; τ = q̂/(1-q̂). Sieve size k chosen by the
    cross-validated one-step risk (Alg. 4, eq. 5) unless given (tuned: k tuned jointly
    with the final stage on the same risk, see tune.py).
    SIMPLIFIED: additive cosine basis only (interaction order 1, as in the paper's
    experiments)."""

    def __init__(self, k_grid=(1, 2, 3, 4, 5, 6), n_splits=5, random_state=42):
        self.k_grid, self.n_splits, self.random_state = k_grid, n_splits, random_state

    def fit(self, X, W, Y, propensity=None, lgbm_params: dict = None, k: int = None,
            m1_params: dict = None, m0_params: dict = None, e_lgbm_params: dict = None):
        rs = self.random_state
        folds = ep_folds(X, self.n_splits, rs)
        mu1, mu0, e = ep_nuisances(X, W, Y, propensity, folds, rs, m1_params, m0_params, e_lgbm_params)
        if k is None:  # Alg. 4
            cache = {}
            self.cv_risk_ = {kk: ep_cv_risk(X, W, Y, mu1, mu0, e, folds, kk, lgbm_params, rs, cache)
                             for kk in self.k_grid}
            k = min(self.cv_risk_, key=self.cv_risk_.get)
        self.k_ = int(k)
        # Alg. 3 on all data
        m1s, m0s = ep_debias(_cosine_sieve(X, self.k_), W, Y, mu1, mu0, e)
        self._final = ep_final_model(lgbm_params, rs).fit(X, m1s / (m1s + m0s), sample_weight=m1s + m0s)
        return self

    def predict_ratio_cate(self, X, propensity=None):
        q = clip(self._final.predict(X), EPS_BOUNDS)  # cross_entropy: predict returns q̂
        return q / (1 - q)


class XLearner(Stage2Mixin, BaseLearner):
    """X-Learner (Künzel et al. 2019), difference scale:
    τ̂(x) = ê(x) · τ̂₀(x) + (1 − ê(x)) · τ̂₁(x)."""
    ROLES = ('tau1', 'tau0')

    def __init__(self, random_state=42):
        self.random_state = random_state

    def stage1(self, X, W, Y, propensity=None, m1_params=None, m0_params=None, e_params=None):
        rs = self.random_state
        # Stage 1: T-Learner outcome models
        self._m1 = _clf(m1_params, rs).fit(X[W == 1], Y[W == 1])
        self._m0 = _clf(m0_params, rs).fit(X[W == 0], Y[W == 0])
        mu1 = clip(self._m1.predict_proba(X)[:, 1], EPS_BOUNDS)
        mu0 = clip(self._m0.predict_proba(X)[:, 1], EPS_BOUNDS)

        # Stage 3: propensity for blending (fitted only without a design e)
        self._e_model = None
        if propensity is None:
            self._e_model = _clf(e_params, rs).fit(X, W)

        # Stage 2 targets: imputed effects per arm, one CATE model each
        return {'tau1': (W == 1, Y[W == 1] - mu0[W == 1], None),
                'tau0': (W == 0, mu1[W == 0] - Y[W == 0], None)}

    def predict_difference_cate(self, X, propensity=None):
        e = propensity if propensity is not None else self._e_model.predict_proba(X)[:, 1]
        e = clip(np.asarray(e, dtype=float), EPS_BOUNDS)
        return e * self._models['tau0'].predict(X) + (1.0 - e) * self._models['tau1'].predict(X)


class RLearner(Stage2Mixin, BaseLearner):
    """R-Learner (Nie & Wager 2021), difference scale; cross-fits m(x) and e(x)."""
    ROLES = ('final',)

    def __init__(self, n_splits=5, random_state=42):
        self.n_splits = n_splits
        self.random_state = random_state

    def stage1(self, X, W, Y, propensity=None, m_params=None, e_params=None):
        n = len(Y)
        m_cf, e_cf = np.zeros(n), np.zeros(n)
        rs = self.random_state

        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=rs)
        for tr, te in kf.split(X):
            Xtr, Xte, Wtr, Ytr = X.iloc[tr], X.iloc[te], W[tr], Y[tr]
            m_cf[te] = _clf(m_params, rs).fit(Xtr, Ytr).predict_proba(Xte)[:, 1]
            e_cf[te] = _e_hat(propensity, te, Xtr, Wtr, Xte, rs, e_params)

        m_cf = clip(m_cf, EPS_BOUNDS)
        e_cf = clip(e_cf, EPS_BOUNDS)
        Y_tilde, W_tilde = Y - m_cf, W - e_cf

        # Pseudo-outcome Ỹ/W̃ with |W̃| floored at 1e-5, as EconML's NonParamDML;
        # weighted L2 with weights W̃² = the R-loss.
        W_tilde_safe = np.copysign(np.maximum(np.abs(W_tilde), 1e-5), W_tilde)
        return {'final': (None, Y_tilde / W_tilde_safe, W_tilde ** 2)}

    def predict_difference_cate(self, X, propensity=None):
        return self._models['final'].predict(X)


class DRLearner(Stage2Mixin, BaseLearner):
    """AIPW DR-Learner (Kennedy 2023), difference scale:
    Γ = μ̂₁ − μ̂₀ + W(Y − μ̂₁)/ê − (1−W)(Y − μ̂₀)/(1−ê)."""
    ROLES = ('final',)

    def __init__(self, n_splits=5, random_state=42):
        self.n_splits = n_splits
        self.random_state = random_state

    def stage1(self, X, W, Y, propensity=None, m1_params=None, m0_params=None, e_params=None):
        n = len(Y)
        mu1_cf, mu0_cf, e_cf = np.zeros(n), np.zeros(n), np.zeros(n)
        rs = self.random_state

        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=rs)
        for tr, te in kf.split(X):
            Xtr, Xte, Wtr, Ytr = X.iloc[tr], X.iloc[te], W[tr], Y[tr]
            m1 = _clf(m1_params, rs).fit(Xtr[Wtr == 1], Ytr[Wtr == 1])
            m0 = _clf(m0_params, rs).fit(Xtr[Wtr == 0], Ytr[Wtr == 0])
            mu1_cf[te] = m1.predict_proba(Xte)[:, 1]
            mu0_cf[te] = m0.predict_proba(Xte)[:, 1]
            e_cf[te] = _e_hat(propensity, te, Xtr, Wtr, Xte, rs, e_params)

        mu1_cf = clip(mu1_cf, EPS_BOUNDS)
        mu0_cf = clip(mu0_cf, EPS_BOUNDS)
        e_cf = clip(e_cf, EPS_BOUNDS)

        psi = mu1_cf - mu0_cf + W * (Y - mu1_cf) / e_cf - (1 - W) * (Y - mu0_cf) / (1 - e_cf)
        return {'final': (None, psi, None)}

    def predict_difference_cate(self, X, propensity=None):
        return self._models['final'].predict(X)


ALL_LEARNER = {
    'S':               lambda rs: SLearner(rs),
    'T':               lambda rs: TLearner(rs),
    'X':               lambda rs: XLearner(rs),
    'R':               lambda rs: RLearner(random_state=rs),
    'DR':              lambda rs: DRLearner(random_state=rs),
    'Q':               lambda rs: QLearner(rs),
    'Q-Simple':        lambda rs: QSimpleLearner(rs),
    'DR-S':            lambda rs: DRSLearner(scale='direct', random_state=rs),
    'DR-T':            lambda rs: DRTLearner(scale='direct', random_state=rs),
    'DR-Q':            lambda rs: DRQLearner(scale='direct', random_state=rs),
    'DR-Q-Simple':     lambda rs: DRQSimpleLearner(scale='direct', random_state=rs),
    'DR-S log':        lambda rs: DRSLearner(scale='log', random_state=rs),
    'DR-T log':        lambda rs: DRTLearner(scale='log', random_state=rs),
    'DR-Q log':        lambda rs: DRQLearner(scale='log', random_state=rs),
    'DR-Q-Simple log': lambda rs: DRQSimpleLearner(scale='log', random_state=rs),
    'EP':              lambda rs: EPLearner(random_state=rs),  # additive sieve, untuned; see docstring
}


def get_learner(name: str, random_state: int = 42) -> BaseLearner:
    """Get learner by name. See ALL_LEARNER.keys() for all options."""
    if name not in ALL_LEARNER:
        raise ValueError(f"Unknown: '{name}'. Available: {list(ALL_LEARNER.keys())}")
    return ALL_LEARNER[name](random_state)
