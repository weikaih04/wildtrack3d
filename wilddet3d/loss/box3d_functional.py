"""Authoritative matched 3D regression terms used by image and video criteria."""

REGRESSION_GROUPS = {
    'loss_delta_2d': slice(0, 2), 'loss_depth': slice(2, 3),
    'loss_dim': slice(3, 6), 'loss_rot': slice(6, None),
}


def box3d_regression_terms(predicted, encoded_targets, coordinate_weights=None):
    """Unreduced per-object L1 sums. Task adapters own validity and normalization."""
    if predicted.shape != encoded_targets.shape:
        raise ValueError('3D predictions and encoded targets must have identical shapes')
    if coordinate_weights is not None and coordinate_weights.shape != predicted.shape:
        raise ValueError('3D coordinate weights must match predictions')
    result = {}
    for name, coordinates in REGRESSION_GROUPS.items():
        errors = (predicted[..., coordinates] - encoded_targets[..., coordinates]).abs()
        if coordinate_weights is not None:
            errors = errors * coordinate_weights[..., coordinates]
        result[name] = errors.sum(-1)
    return result


def auxiliary_loss_terms(losses, stage, weight=1.0):
    """One naming/weighting convention for both decoder auxiliary-loss paths."""
    return {f'd{stage}.{name}': value * weight for name, value in losses.items()}
