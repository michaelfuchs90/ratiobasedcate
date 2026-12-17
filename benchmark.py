"""
Resume-aware, seed-parallel benchmark loop: one job = one (dataset, seed), fitting
every learner without a row in the results CSV yet.

Failed or inapplicable learners get a row with the reason in ``error``; if only the
calibration fails, Qini is kept and the reason goes to ``cal_error``. Difference
learners are converted via tau_r = 1 + tau_d / mu_0(x). Without a design propensity
(observational data) the metrics are also reported IPW-weighted (``*_ipw``).
"""

import os
from collections import Counter
from typing import Iterable

import numpy as np
import pandas as pd
import lightgbm as lgb
from joblib import Parallel, delayed
from tqdm import tqdm

from datasets import get_dataset, OBS_DATASETS
from learner import get_learner, clip, EPS, EPS_BOUNDS, LGBM_PARAMS
from metrics import qini_coefficient_ratio, calibration_ratio


# '<name>_tuned' uses the params tune.py stored for <name>; *-Qini: tuned on CV Qini.
TUNED_SUFFIX = '_tuned'
TUNED_MODEL = {'S-Qini': 'S', 'Q-Simple-Qini': 'Q-Simple', 'Q-Qini': 'Q'}  # tuned-params row -> learner class
TUNED_PARAMS_BASE = 'results/tuned_params.csv'
# A run in parallel to the main notebook (benchmark_kopie.ipynb) writes its tuned rows to its own
# file, set by this env var (also seen by joblib workers); reading merges it with the base file.
TUNED_PARAMS_CSV = os.environ.get('RATIOCATE_TUNED_CSV', TUNED_PARAMS_BASE)

# Stage-2 tuning (tune.py, CV weighted MSE of the second-stage target): tuned learner ->
# {fit kwarg: tuned-params row}. Nuisances reuse tuned rows ('M' = Y on X, log-loss);
# 'e_params' only without a design propensity. Difference learners also convert to the
# ratio with the tuned T0 model (DIFFERENCE).
_FINAL = ('final_params', 'tau1_params', 'tau0_params')
STAGE2 = {'DR': dict(m1_params='T1', m0_params='T0', e_params='Q', final_params='DR'),
          'R': dict(m_params='M', e_params='Q', final_params='R'),
          'X': dict(m1_params='T1', m0_params='T0', e_params='Q', tau1_params='X1', tau0_params='X0')}
for _sc in ('', ' log'):
    STAGE2['DR-T' + _sc] = dict(m1_params='T1', m0_params='T0', e_params='Q', final_params='DR-T' + _sc)
    STAGE2['DR-S' + _sc] = dict(s_params='S', e_params='Q', final_params='DR-S' + _sc)
    STAGE2['DR-Q' + _sc] = dict(p_params='Q-Simple', m_params='M', e_params='Q', final_params='DR-Q' + _sc)
    STAGE2['DR-Q-Simple' + _sc] = dict(p_params='Q-Simple', final_params='DR-Q-Simple' + _sc)
DIFFERENCE = ('X', 'R', 'DR')


def load_tuned_params(path: str = None) -> dict:
    """{(base_learner, dataset_name): lgbm_params}, or {} if nothing is tuned yet;
    EP rows also carry the sieve size ``k`` (column empty for the others). Default:
    the base file plus TUNED_PARAMS_CSV if that differs."""
    from tune import SEARCH_SPACE  # lazy: tune imports benchmark
    out = {}
    for p in ([path] if path else dict.fromkeys([TUNED_PARAMS_BASE, TUNED_PARAMS_CSV])):
        if not os.path.exists(p):
            continue
        for _, row in pd.read_csv(p).iterrows():
            params = {c: kind(row[c]) for c, (kind, *_) in SEARCH_SPACE.items()}
            if 'k' in row and pd.notna(row['k']):
                params['k'] = int(row['k'])
            out[(row['learner'], row['dataset'])] = dict(params, subsample_freq=1)
    return out


def needs_ep_e(dataset_name: str) -> bool:
    """Tuned EP / stage-2 learners take their e-model from the Q row where there is no
    design propensity."""
    return dataset_name in OBS_DATASETS or dataset_name.startswith('synthconf')


def stage2_needs(learner: str, dataset_name: str, final: bool = True) -> set:
    """Tuned-params rows a tuned stage-2 learner needs (``final``: incl. its own rows)."""
    spec = STAGE2[learner]
    rows = {r for k, r in spec.items() if (final or k not in _FINAL)
            and (k != 'e_params' or needs_ep_e(dataset_name))}
    if learner in DIFFERENCE:
        rows.add('T0')  # ratio conversion
    return {(r, dataset_name) for r in rows}


def _fit_kwargs(learner_name: str, dataset_name: str, propensity, tuned_params: dict):
    """(base learner name, fit kwargs); a Q row holds e-model params, its
    p-model reuses the Q-Simple row (same task); Q-Qini = the Q row's e-model
    plus its own Qini-tuned p-model."""
    kwargs = dict(propensity=propensity)
    if not learner_name.endswith(TUNED_SUFFIX):
        return learner_name, kwargs
    base = learner_name[:-len(TUNED_SUFFIX)]
    if base == 'T':  # two rows: one per arm
        kwargs['m1_params'] = tuned_params[('T1', dataset_name)]
        kwargs['m0_params'] = tuned_params[('T0', dataset_name)]
    elif base == 'EP':  # nuisances: tuned T arms (+ Q's e-model); final stage + k: EP row
        kwargs['m1_params'] = tuned_params[('T1', dataset_name)]
        kwargs['m0_params'] = tuned_params[('T0', dataset_name)]
        if propensity is None:
            kwargs['e_lgbm_params'] = tuned_params[('Q', dataset_name)]
        params = dict(tuned_params[('EP', dataset_name)])
        kwargs['k'] = params.pop('k')
        kwargs['lgbm_params'] = params
    elif base in STAGE2:
        for kw, row in STAGE2[base].items():
            if kw != 'e_params' or propensity is None:
                kwargs[kw] = tuned_params[(row, dataset_name)]
    elif base in ('Q', 'Q-Qini'):
        kwargs['e_lgbm_params'] = tuned_params[('Q', dataset_name)]
        kwargs['lgbm_params'] = tuned_params[('Q-Simple' if base == 'Q' else base, dataset_name)]
    else:
        kwargs['lgbm_params'] = tuned_params[(base, dataset_name)]
    return TUNED_MODEL.get(base, base), kwargs


def ipw_weights(X_train, W_train, X_test, W_test, seed: int) -> np.ndarray:
    """1/ê for treated, 1/(1-ê) for control test rows; ê = LightGBM default
    nuisance fitted on the training rows."""
    e_model = lgb.LGBMClassifier(**LGBM_PARAMS, random_state=seed).fit(X_train, W_train)
    e_test = clip(e_model.predict_proba(X_test)[:, 1], EPS_BOUNDS)
    return np.where(W_test == 1, 1 / e_test, 1 / (1 - e_test))


def _mu0_test(data, seed: int, params: dict = None) -> np.ndarray:
    """mu_0 on the test rows (control-only LightGBM, default or ``params``), for difference learners."""
    mu0_model = lgb.LGBMClassifier(**{**LGBM_PARAMS, **(params or {})}, random_state=seed)
    mu0_model.fit(data.X_train[data.W_train == 0], data.Y_train[data.W_train == 0])
    return mu0_model.predict_proba(data.X_test)[:, 1].clip(EPS, None)


def _fit_predict(data, learner_name: str, dataset_name: str, seed: int, tuned_params: dict,
                 mu0_test: np.ndarray) -> np.ndarray:
    """Fit one learner on the training split; its ratio CATE on the test split."""
    base, kwargs = _fit_kwargs(learner_name, dataset_name, data.propensity_true_train, tuned_params)
    learner = get_learner(base, random_state=seed)
    learner.fit(data.X_train, data.W_train, data.Y_train, **kwargs)
    tau_r = learner.predict_ratio_cate(data.X_test, propensity=data.propensity_true_test)
    if tau_r is None:
        tau_r = 1.0 + learner.predict_difference_cate(data.X_test, propensity=data.propensity_true_test) / mu0_test
    return tau_r


def _run_seed(dataset_name: str, run_idx: int, seed: int, learners: list, tuned_params: dict):
    """Fit and score ``learners`` on one (dataset, seed); one row per learner."""
    data = get_dataset(dataset_name, random_state=seed)
    tau_true = data.tau_true_test if data.oracle_truth else None
    mu0_true = data.mu0_true_test if data.oracle_truth else None
    mu0_test = _mu0_test(data, seed)

    ipw = None
    if data.propensity_true_train is None:
        ipw = ipw_weights(data.X_train, data.W_train, data.X_test, data.W_test, seed)

    mu0_tuned = None  # tuned difference learners convert with the tuned T0 model
    rows = []
    for learner_name in learners:
        row = dict(dataset=dataset_name, learner=learner_name, run=run_idx, seed=seed, error=None, cal_error=None)
        rows.append(row)
        if 'Simple' in learner_name and data.propensity_true_train is None:
            row['error'] = 'needs a known constant propensity'
            continue
        try:
            mu0 = mu0_test
            if learner_name in [d + TUNED_SUFFIX for d in DIFFERENCE]:
                if mu0_tuned is None:
                    mu0_tuned = _mu0_test(data, seed, tuned_params[('T0', dataset_name)])
                mu0 = mu0_tuned
            tau_r = _fit_predict(data, learner_name, dataset_name, seed, tuned_params, mu0)
            row['frac_nonpos'] = float(np.mean(tau_r <= 0))  # share hitting the cal floor
            row['qini_ratio'] = qini_coefficient_ratio(tau_r, data.W_test, data.Y_test, mu0_true, tau_true)
            if ipw is not None:
                row['qini_ratio_ipw'] = qini_coefficient_ratio(tau_r, data.W_test, data.Y_test, weights=ipw)
            try:
                row.update(calibration_ratio(tau_r, data.W_test, data.Y_test, tau_true))
                if ipw is not None:
                    cal = calibration_ratio(tau_r, data.W_test, data.Y_test, weights=ipw)
                    row.update({f'{k}_ipw': v for k, v in cal.items() if k.endswith('_binned')})
            except Exception as e:
                row['cal_error'] = f"{type(e).__name__}: {e}"
        except Exception as e:
            row['error'] = f"{type(e).__name__}: {e}"
    return rows


def run_benchmark(
    datasets: Iterable[str],
    learners: Iterable[str],
    n_runs: int,
    base_seed: int,
    results_csv: str,
    *,
    n_jobs: int = 1,
    checkpoint_every: int = 10,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run every (dataset, seed = base_seed + run) job with pending learners,
    resuming from ``results_csv``. Each worker holds its own data cache (Criteo
    ~1.5 GB) -- size ``n_jobs`` to the available memory."""
    results = pd.read_csv(results_csv).to_dict('records') if os.path.exists(results_csv) else []
    done = {(r['dataset'], r['learner'], r['seed']) for r in results}

    learners = list(learners)
    jobs = []
    for dataset_name in datasets:
        for run_idx in range(n_runs):
            seed = base_seed + run_idx
            pending = [l for l in learners if (dataset_name, l, seed) not in done]
            if pending:
                jobs.append((dataset_name, run_idx, seed, pending))
    if verbose:
        print(f"{len(results)} existing rows, {len(jobs)} (dataset, seed) jobs to run")
    if not jobs:
        return pd.DataFrame(results)

    tuned_params = load_tuned_params()
    needed = {(l[:-len(TUNED_SUFFIX)], ds) for ds, _, _, pending in jobs for l in pending
              if l.endswith(TUNED_SUFFIX)}
    needed |= {(arm, ds) for l, ds in needed if l == 'T' for arm in ('T1', 'T0')}  # T_tuned
    needed -= {(l, ds) for l, ds in needed if l == 'T'}
    needed |= {('Q-Simple', ds) for l, ds in needed if l == 'Q'}  # Q_tuned's p-model
    needed |= {('Q', ds) for l, ds in needed if l == 'Q-Qini'}    # Q-Qini_tuned's e-model
    needed |= {(arm, ds) for l, ds in needed if l == 'EP' for arm in ('T1', 'T0')}  # EP_tuned
    needed |= {('Q', ds) for l, ds in needed if l == 'EP' and needs_ep_e(ds)}
    needed |= {r for l, ds in list(needed) if l in STAGE2 for r in stage2_needs(l, ds)}
    needed -= {(l, ds) for l, ds in needed if l == 'X'}  # X_tuned: rows X1 / X0
    missing = needed - tuned_params.keys()
    if missing:
        raise ValueError(f"No tuned params for {sorted(missing)}; run tune.py first.")

    outputs = Parallel(n_jobs=n_jobs, return_as='generator_unordered')(
        delayed(_run_seed)(*job, tuned_params) for job in jobs)
    cal_errors = Counter()
    for i, rows in enumerate(tqdm(outputs, total=len(jobs), disable=not verbose), 1):
        results.extend(rows)
        if verbose:
            for r in rows:
                if r['error']:
                    print(f"\n{r['learner']} on {r['dataset']} (seed {r['seed']}): {r['error']}")
                elif r['cal_error']:
                    cal_errors[r['learner'], r['cal_error']] += 1
        if i % checkpoint_every == 0 or i == len(jobs):
            pd.DataFrame(results).to_csv(results_csv, index=False)
    for (learner, msg), k in cal_errors.items():
        print(f"cal_error {learner} ({k} rows): {msg}")

    return pd.DataFrame(results)
