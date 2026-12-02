"""
pipeline.py
Optuna objective functions, progress callbacks, and eval_pipe.

objective_xgb and objective_rf take X, y, cv, groups as explicit arguments.
"""


from __future__ import annotations

import numpy as np



# ---
# objective_xgb
# ---
def objective_xgb(trial, X, y, cv, groups, n_chem_features=None, *, discrete_mask=None):
    return _objective(trial, X, y, cv, groups, 'xgb', 'mi', discrete_mask)


# ---
# objective_rf
# ---

from sklearn.model_selection import cross_validate


from models import build_publication_pipeline, scoring_ordinal


from config import RANDOM_STATE


def _objective(trial, X, y, cv, groups, model_family, representation, discrete_mask):
    if discrete_mask is None:
        raise ValueError('Inner-fold model selection requires an explicit raw feature mask.')
    setting = trial.suggest_categorical('setting_index', [0, 1, 2, 3])
    schema = {'feature_names': [f'x{i}' for i in range(np.asarray(X).shape[1])],
              'discrete_mask': np.asarray(discrete_mask, dtype=bool)}
    pipeline = build_publication_pipeline(model_family, representation, 'ordinal', setting, schema)
    results = cross_validate(pipeline, X, y, cv=cv, groups=groups,
                             scoring=scoring_ordinal, n_jobs=1, error_score='raise')
    return float(np.mean(results['test_qwk']))

def objective_rf(trial, X, y, cv, groups, n_chem_features=None, *, discrete_mask=None):
    return _objective(trial, X, y, cv, groups, 'rf', 'mi', discrete_mask)


# ---
# objective_xgb_cl_mi
# ---
def objective_xgb_cl_mi(trial, X, y, cv, groups, n_chem_features=None, *, discrete_mask=None):
    return _objective(trial, X, y, cv, groups, 'xgb', 'cl_mi', discrete_mask)


# ---
# objective_rf_cl_mi
# ---
def objective_rf_cl_mi(trial, X, y, cv, groups, n_chem_features=None, *, discrete_mask=None):
    return _objective(trial, X, y, cv, groups, 'rf', 'cl_mi', discrete_mask)


# ---
# objective_xgb_cl_only
# ---
def objective_xgb_cl_only(trial, X, y, cv, groups, n_chem_features=None, *, discrete_mask=None):
    return _objective(trial, X, y, cv, groups, 'xgb', 'cl_only', discrete_mask)


# ---
# objective_rf_cl_only
# ---
def objective_rf_cl_only(trial, X, y, cv, groups, n_chem_features=None, *, discrete_mask=None):
    return _objective(trial, X, y, cv, groups, 'rf', 'cl_only', discrete_mask)


# ---
# progress_callback
# ---
def progress_callback(study, trial):
    print(f'Inner-fold trial {trial.number}: objective={trial.value}')


def progress_callback_cl_xgb(study, trial):
    return progress_callback(study, trial)


def progress_callback_cl_rf(study, trial):
    return progress_callback(study, trial)


# ---
# eval_pipe
# ---
def eval_pipe(name, pipe, X, y, cv, groups, scoring, n_jobs=1):
    """Evaluate a prespecified model; report repeat variability correctly.

    No tuning is performed here. Reusing inner-selected settings on these same
    records is not a nested validation estimate.
    """
    out = cross_validate(pipe, X, y, cv=cv, groups=groups, scoring=scoring,
                         n_jobs=n_jobs, error_score='raise')
    splits = getattr(cv, 'n_splits', 1)
    repeats = getattr(cv, 'n_repeats', 1)
    result = {'model': name, 'protocol': 'prespecified_model_cv', 'metrics': {}}
    for key, scores in out.items():
        if not key.startswith('test_'):
            continue
        values = np.asarray(scores, dtype=float)
        units = values.reshape(repeats, splits).mean(axis=1) if repeats > 1 else values
        result['metrics'][key[5:]] = {'mean': float(units.mean()),
            'sd': float(units.std(ddof=1)) if len(units) > 1 else None,
            'sd_unit': 'repeat_mean' if repeats > 1 else 'fold',
            'fold_values': values.tolist()}
    return result


# ---
# suggest_rf_params / suggest_xgb_params
# ---
def suggest_rf_params(trial):
    from config import PUBLICATION_RF_SETTINGS
    return dict(PUBLICATION_RF_SETTINGS[trial.suggest_categorical('setting_index', [0, 1, 2, 3])])


def suggest_xgb_params(trial):
    from config import PUBLICATION_XGB_SETTINGS
    return dict(PUBLICATION_XGB_SETTINGS[trial.suggest_categorical('setting_index', [0, 1, 2, 3])])


# ---
# Objective factory
# ---
def make_objective(model_type, with_cl=False, *, X, y, cv, groups, discrete_mask):
    def objective(trial):
        return _objective(trial, X, y, cv, groups, model_type,
                          'cl_mi' if with_cl else 'mi', discrete_mask)
    return objective


# ---
# Optuna helpers
# ---
def make_progress_callback(label):
    return progress_callback


def run_study(label, model_type, with_cl, *, X, y, cv, groups, discrete_mask):
    """Fresh four-setting search; no cross-dataset persistent trial reuse."""
    import optuna
    study = optuna.create_study(direction='maximize',
        sampler=optuna.samplers.GridSampler({'setting_index': [0, 1, 2, 3]}, seed=RANDOM_STATE))
    study.optimize(make_objective(model_type, with_cl, X=X, y=y, cv=cv,
                                  groups=groups, discrete_mask=discrete_mask), n_trials=4)
    return study
