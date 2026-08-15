import warnings

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import kendalltau, pearsonr, spearmanr


def _five_parameter(x, beta1, beta2, beta3, beta4, beta5):
    return beta1 * (0.5 - 1.0 / (1.0 + np.exp(
        np.clip(beta2 * (x - beta3), -60, 60)))) + beta4 * x + beta5


def _finite_pair(target, prediction):
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    if target.shape != prediction.shape or target.size < 2:
        raise ValueError('target and prediction must match and contain >=2 values')
    mask = np.isfinite(target) & np.isfinite(prediction)
    if mask.sum() < 2:
        raise ValueError('At least two finite target/prediction pairs are required')
    return target[mask], prediction[mask]


def compute_dqa_metrics(target, prediction):
    target, prediction = _finite_pair(target, prediction)
    raw_srocc = float(spearmanr(target, prediction).statistic)
    raw_krocc = float(kendalltau(target, prediction).statistic)
    raw_plcc = float(pearsonr(target, prediction).statistic)
    raw_rmse = float(np.sqrt(np.mean((target - prediction) ** 2)))

    fitted = prediction
    method = 'five_parameter_logistic_scipy_curve_fit'
    fallback = None
    try:
        initial = [
            float(target.max() - target.min()), 1.0,
            float(np.median(prediction)), 0.0, float(target.mean())]
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            params, _ = curve_fit(
                _five_parameter, prediction, target, p0=initial,
                maxfev=50000)
        fitted = _five_parameter(prediction, *params)
        if not np.isfinite(fitted).all():
            raise FloatingPointError('non-finite logistic predictions')
    except Exception as error:
        method = 'raw_prediction_fallback'
        fallback = f'{type(error).__name__}: {error}'

    return {
        'raw_srocc': raw_srocc,
        'raw_krocc': raw_krocc,
        'raw_plcc': raw_plcc,
        'raw_rmse': raw_rmse,
        'logistic_plcc': float(pearsonr(target, fitted).statistic),
        'logistic_rmse': float(np.sqrt(np.mean((target - fitted) ** 2))),
        'logistic_fit_method': method,
        'logistic_fit_fallback': fallback,
        'n': int(target.size),
    }
