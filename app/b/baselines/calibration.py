"""Train and apply the B condition-based RUL bias calibration."""

import re
import time

import numpy as np


METADATA_KEY = 'rul_condition_calibration'
VERSION = 1
MARGIN = .30
RAMP = .35
CAP_MINUTES = 120.
FOURIER_FEATURES = 96
BEARING_IDS = re.compile(r'xjtu_(Bearing[123]_\d+)_s\d+')
PROJECTION_SHA256 = re.compile(r'sha256:[0-9a-f]{64}')


def _supported_bearings(train):
    groups = []
    for identity in train['ids']:
        match = BEARING_IDS.fullmatch(identity)
        if match is None:
            return None
        groups.append(match.group(1))
    bearings, counts = np.unique(groups, return_counts=True)
    if not len(bearings) or counts.min() < 4 or counts.sum() - counts.max() < 90:
        return None
    counts_by_condition = np.bincount([int(name[7]) for name in bearings], minlength=4)
    if counts_by_condition[1:].min() < 2:
        return None
    return np.asarray(groups), bearings


def _subset(train, keep):
    return {
        **train,
        'ids': np.asarray(train['ids'])[keep].tolist(),
        'x': train['x'][keep],
        'y': train['y'][keep],
        'sha256': None,
    }


def _features(x, magnitude, center, width, projections, phase):
    normalized = np.clip((np.arcsinh(x / magnitude) - center) / width, -6., 6.)
    fourier = np.cos(normalized @ projections + phase)
    return np.column_stack([
        np.ones(len(x)), normalized / np.sqrt(x.shape[1]), fourier / np.sqrt(len(phase)),
    ])


def fit_calibration(train, fit_reference, *, deadline=None):
    """Fit from the released training projection or return None when ineligible.

    ``fit_reference(fit_subset, trace_subset)`` continues the uncalibrated
    reference on its first argument, using the fixed reference schedule.
    The second argument only supports training traces and is part of that same
    fit subset. Predictions on the excluded bearing calibrate the offsets.
    A supplied deadline is an absolute time from ``time.monotonic()``.
    """
    support = _supported_bearings(train)
    if support is None:
        return None
    groups, bearings = support
    errors = {condition: [] for condition in (1, 2, 3)}
    for name in bearings:
        if deadline is not None and time.monotonic() >= deadline:
            return None
        held_out = groups == name
        fitting = _subset(train, ~held_out)
        trace = _subset(fitting, np.arange(len(fitting['y'])) < 48)
        fitted = fit_reference(fitting, trace)
        if fitted is None:
            return None
        prediction = fitted.predict(train['x'][held_out])
        bias = float(np.mean(prediction - train['y'][held_out]))
        if not np.isfinite(bias):
            return None
        errors[int(name[7])].append(bias)
    if deadline is not None and time.monotonic() >= deadline:
        return None

    x = train['x']
    magnitude = np.maximum(np.median(abs(x), axis=0), 1e-8)
    transformed = np.arcsinh(x / magnitude)
    lower, center, upper = np.quantile(transformed, [.25, .5, .75], axis=0)
    width = np.maximum(upper - lower, .03)
    rng = np.random.default_rng(42)
    projections = rng.normal(size=(x.shape[1], FOURIER_FEATURES)) / (np.sqrt(x.shape[1]) * .85)
    phase = rng.uniform(0., 2 * np.pi, size=FOURIER_FEATURES)
    design = _features(x, magnitude, center, width, projections, phase)
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    labels = [int(name[7]) - 1 for name in groups]
    weights = 1. / counts[inverse]
    weights /= weights.sum()
    weighted_design = design.T * weights
    penalty = np.eye(design.shape[1]) * .006
    penalty[0, 0] = 0.
    coefficients = np.linalg.solve(weighted_design @ design + penalty, weighted_design @ np.eye(3)[labels])
    bias = [float(np.median(errors[condition])) for condition in (1, 2, 3)]

    metadata = {
        'version': VERSION,
        'train_sha256': train.get('sha256'),
        'magnitude': magnitude.tolist(),
        'center': center.tolist(),
        'width': width.tolist(),
        'projections': projections.tolist(),
        'phase': phase.tolist(),
        'coefficients': coefficients.tolist(),
        'bias': bias,
    }
    if deadline is not None and time.monotonic() >= deadline:
        return None
    compile_calibration(metadata, x.shape[1])
    return metadata


class Calibration:
    def __init__(self, magnitude, center, width, projections, phase, coefficients, bias):
        self.magnitude = magnitude
        self.center = center
        self.width = width
        self.projections = projections
        self.phase = phase
        self.coefficients = coefficients
        self.offsets = np.clip(bias, -CAP_MINUTES, CAP_MINUTES)

    def apply(self, features, predictions):
        design = _features(features, self.magnitude, self.center, self.width, self.projections, self.phase)
        scores = design @ self.coefficients
        label = scores.argmax(axis=1)
        margin = scores.max(axis=1) - np.partition(scores, 1, axis=1)[:, 1]
        strength = np.clip((margin - MARGIN) / RAMP, 0., 1.)
        return np.maximum(0., predictions - strength * self.offsets[label])

    def apply_one(self, features, prediction):
        return float(self.apply(np.asarray(features)[None, :], np.asarray([prediction]))[0])


def compile_calibration(metadata, feature_count):
    """Validate serialized calibration parameters and precompute offsets."""
    if metadata is None:
        return None
    if type(metadata) is not dict or type(metadata.get('version')) is not int or metadata['version'] != VERSION:
        raise ValueError('Invalid B calibration metadata version')
    fingerprint = metadata.get('train_sha256')
    if fingerprint is not None and (type(fingerprint) is not str or not PROJECTION_SHA256.fullmatch(fingerprint)):
        raise ValueError('Invalid B calibration training projection digest')
    expected_shapes = {
        'magnitude': (feature_count,),
        'center': (feature_count,),
        'width': (feature_count,),
        'projections': (feature_count, FOURIER_FEATURES),
        'phase': (FOURIER_FEATURES,),
        'coefficients': (1 + feature_count + FOURIER_FEATURES, 3),
        'bias': (3,),
    }
    parameters = {}
    for name, shape in expected_shapes.items():
        try:
            array = np.asarray(metadata[name], dtype=np.float64)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f'Invalid B calibration parameter {name}') from exc
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f'Invalid B calibration parameter {name}')
        parameters[name] = array
    if np.any(parameters['magnitude'] <= 0.) or np.any(parameters['width'] <= 0.):
        raise ValueError('Invalid B calibration feature scales')
    return Calibration(**parameters)
