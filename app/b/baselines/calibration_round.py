"""Offer the B calibration once its reference network is ready."""

import copy
import time

import numpy as np

from .calibration import METADATA_KEY, fit_calibration
from .rul import Predictor, continue_parent, grouped_ids, metrics


CALIBRATION_PLAN = 'condition_calibration'
PENDING_KEY = 'rul_pending_condition_calibration'
REFERENCE_PLAN = 'vibration95'
REFERENCE_EPOCHS = (1, 4)


def pending_for(parent, train):
    pending = parent.parent.meta.get(PENDING_KEY)
    expected_curves = ['rul-curve-v3', train['sha256'], 'vibration_clusters']
    if (pending is None or pending['train_sha256'] != train['sha256']
            or parent.parent.meta.get('rul_curve_fit') != expected_curves):
        return None
    return pending


def ready(parent, train, validation):
    pending = pending_for(parent, train)
    if pending is None or pending['selected_epochs'] != list(REFERENCE_EPOCHS):
        return False
    groups = grouped_ids(validation)
    return groups is not None and len(np.unique(groups)) >= 2


def track_candidate(parent, candidate, train, plan, trace, reference_options, round_index, started, wall_seconds):
    candidate.parent.meta.pop(PENDING_KEY, None)
    if plan != REFERENCE_PLAN or trace['grouping'] != 'vibration_clusters' or candidate.curve is None:
        return {}
    pending = pending_for(parent, train)
    epochs = [] if pending is None else pending['selected_epochs']
    selected = [*epochs, trace['selected_epoch']]
    if selected != list(REFERENCE_EPOCHS[:len(selected)]):
        return {}
    if pending is not None:
        candidate.parent.meta[PENDING_KEY] = {**pending, 'selected_epochs': selected}
        return {'calibration_reference_epochs': selected}
    if round_index != 1:
        return {}

    now = time.monotonic()
    deadline = now + 12.
    if isinstance(wall_seconds, (int, float)) and wall_seconds > 0:
        deadline = min(deadline, started + wall_seconds - 10.)
    if deadline - now < 1.:
        return {'calibration_preparation': 'time_budget'}
    steps = 0

    def fit_reference(fitting, trace_data):
        nonlocal steps
        fitted = parent
        for epoch in REFERENCE_EPOCHS:
            if time.monotonic() >= deadline:
                return None
            options = {**reference_options, 'epochs': epoch}
            fitted, result = continue_parent(fitted, fitting, trace_data, options, fixed_epoch=True)
            steps += result['trained_steps']
        return fitted

    calibration = fit_calibration(train, fit_reference, deadline=deadline)
    record = {'calibration_fit_seconds': time.monotonic() - now, 'calibration_cv_optimizer_steps': steps}
    if calibration is not None:
        candidate.parent.meta[PENDING_KEY] = {**calibration, 'selected_epochs': selected}
        record['calibration_reference_epochs'] = selected
    return record


def activate(parent, train):
    pending = pending_for(parent, train)
    if pending is None:
        raise ValueError('No B calibration for current training projection')
    model = copy.deepcopy(parent.parent)
    model.meta.pop(PENDING_KEY)
    model.meta[METADATA_KEY] = {key: value for key, value in pending.items() if key != 'selected_epochs'}
    return Predictor(model, parent.curve, parent.stages, parent.anchor)


def validation_guard(validation, original, candidate):
    names = grouped_ids(validation)
    target = validation['y']
    prediction = candidate.predict(validation['x'])
    before = metrics(original, target)['rmse']
    after = metrics(prediction, target)['rmse']
    bearings = {}
    for name in np.unique(names):
        mask = names == name
        bearings[str(name)] = {
            'before': metrics(original[mask], target[mask])['rmse'],
            'after': metrics(prediction[mask], target[mask])['rmse'],
        }
    near_failure = target < 60
    low_before = metrics(original[near_failure], target[near_failure])['mae'] if near_failure.any() else None
    low_after = metrics(prediction[near_failure], target[near_failure])['mae'] if near_failure.any() else None
    passed = (
        after < before and max(row['after'] for row in bearings.values()) <= max(row['before'] for row in bearings.values())
        and np.mean([row['after'] for row in bearings.values()]) <= np.mean([row['before'] for row in bearings.values()])
        and sum(row['after'] < row['before'] for row in bearings.values()) > len(bearings) / 2
        and all(row['after'] <= 1.01 * row['before'] for row in bearings.values())
        and (low_before is None or low_after <= low_before)
    )
    return dict(active=True, passed=bool(passed), bearings=bearings, before=before, after=after,
                low_rul_mae_before=low_before, low_rul_mae_after=low_after)
