"""
Conformal prediction core for Naive, APS, and RAPS
based on softmax probabilities
"""

from typing import Tuple, Dict, Optional
import numpy as np
from scipy.special import softmax


# Helper
def logits_to_probs(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """
    logits: shape (N, K) or (K,)
    temperature: scalar temperature T (Platt scaling-like)
    """
    return softmax(logits / temperature, axis=-1)


# Platt (temperature) scaling
def platt_scale_temperature(
    logits: np.ndarray,
    labels: np.ndarray,
    max_iters: int = 50,
    lr: float = 0.01,
    eps: float = 1e-3,
) -> float:
    """
    Very simple 1D gradient descent to find temperature T that minimizes
    NLL on the given (logits, labels).
    Operates fully in numpy for simplicity.
    """
    N, K = logits.shape
    T = 1.3

    for _ in range(max_iters):
        # compute probabilities and NLL
        scaled = logits / T
        probs = softmax(scaled, axis=1)
        # negative log-likelihood
        nll = -np.log(probs[np.arange(N), labels] + 1e-12).mean()

        # gradient wrt T
        # d/dT softmax(logits/T) = softmax * ( (E[logits] - logits_y) / T^2 ) etc.
        # We'll approximate with finite differences for simplicity.
        T_eps = T + 1e-4
        scaled_eps = logits / T_eps
        probs_eps = softmax(scaled_eps, axis=1)
        nll_eps = -np.log(probs_eps[np.arange(N), labels] + 1e-12).mean()

        grad = (nll_eps - nll) / (T_eps - T)

        T_new = T - lr * grad
        if abs(T_new - T) < eps:
            T = T_new
            break
        T = T_new

    return float(max(T, 1e-3))


# Generic conformal quantile (split conformal)
def conformal_quantile(E: np.ndarray, alpha: float) -> float:
    """
    E: conformity scores array (size n_calib)
    alpha: miscoverage level
    """
    n = len(E)
    E_sorted = np.sort(E)
    k = int(np.ceil((n + 1) * (1 - alpha))) - 1
    k = min(max(k, 0), n - 1)
    return float(E_sorted[k])


# Naive method
def naive_prediction_set(probs: np.ndarray, alpha: float) -> np.ndarray:
    """
    probs: 1D array of length K
    """
    sorted_idx = np.argsort(-probs)
    sorted_probs = probs[sorted_idx]

    cum = 0.0
    L = 0
    thresh = 1.0 - alpha
    for p in sorted_probs:
        cum += p
        L += 1
        if cum >= thresh:
            break
    return sorted_idx[:L]


def evaluate_naive(
    eval_probs: np.ndarray,
    eval_labels: np.ndarray,
    alpha: float,
) -> Tuple[float, float]:
    """
    Returns (coverage, avg_size) for the naive method.
    Calibration set is not needed (no conformal).
    """
    n = eval_probs.shape[0]
    correct = 0
    total_size = 0.0

    for i in range(n):
        ps = eval_probs[i]
        y = eval_labels[i]
        S = naive_prediction_set(ps, alpha)
        total_size += len(S)
        if y in S:
            correct += 1

    coverage = correct / n
    avg_size = total_size / n
    return coverage, avg_size


# APS (Adaptive Prediction Sets)
def aps_calibration_scores(
    calib_probs: np.ndarray,
    calib_labels: np.ndarray,
) -> np.ndarray:
    """
    For each calibration example, compute E_i as cumulative prob up to true label.
    """
    n, K = calib_probs.shape
    E = np.zeros(n)
    for i in range(n):
        p = calib_probs[i]
        y = calib_labels[i]
        sorted_idx = np.argsort(-p)
        sorted_probs = p[sorted_idx]
        L = np.where(sorted_idx == y)[0][0]
        E[i] = np.sum(sorted_probs[: L + 1])
    return E


def aps_prediction_set(probs: np.ndarray, tau_hat: float) -> np.ndarray:
    sorted_idx = np.argsort(-probs)
    sorted_probs = probs[sorted_idx]
    cum = 0.0
    L = 0
    for p in sorted_probs:
        cum += p
        L += 1
        if cum >= tau_hat:
            break
    return sorted_idx[:L]


def evaluate_aps(
    calib_probs: np.ndarray,
    calib_labels: np.ndarray,
    eval_probs: np.ndarray,
    eval_labels: np.ndarray,
    alpha: float,
) -> Tuple[float, float, float]:
    """
    Returns (coverage, avg_size, tau_hat)
    """
    E = aps_calibration_scores(calib_probs, calib_labels)
    tau_hat = conformal_quantile(E, alpha)
    n = eval_probs.shape[0]
    correct = 0
    total_size = 0.0
    for i in range(n):
        p = eval_probs[i]
        y = eval_labels[i]
        S = aps_prediction_set(p, tau_hat)
        total_size += len(S)
        if y in S:
            correct += 1
    coverage = correct / n
    avg_size = total_size / n
    return coverage, avg_size, tau_hat


# RAPS (Regularized APS)
def raps_calibration_scores(
    calib_probs: np.ndarray,
    calib_labels: np.ndarray,
    k_reg: int,
    lam: float,
) -> np.ndarray:
    """
    E_i = cum prob up to true label + lam * (rank - k_reg)_+
    rank is 1-based.
    """
    n, K = calib_probs.shape
    E = np.zeros(n)
    for i in range(n):
        p = calib_probs[i]
        y = calib_labels[i]
        sorted_idx = np.argsort(-p)
        sorted_probs = p[sorted_idx]
        L = np.where(sorted_idx == y)[0][0]
        rank = L + 1
        cum = np.sum(sorted_probs[:rank])
        penalty = lam * max(rank - k_reg, 0)
        E[i] = cum + penalty
    return E


def raps_prediction_set(
    probs: np.ndarray,
    tau_hat: float,
    k_reg: int,
    lam: float,
) -> np.ndarray:
    """
    Build a RAPS prediction set for a single example.
    """
    sorted_idx = np.argsort(-probs)
    sorted_probs = probs[sorted_idx]
    cum = 0.0
    L = 0
    K = len(sorted_probs)

    for j in range(K):
        rank = j + 1
        tentative_cum = cum + sorted_probs[j]
        penalty = lam * max(rank - k_reg, 0)
        score = tentative_cum + penalty
        if score <= tau_hat:
            cum = tentative_cum
            L = rank
        else:
            break

    if L == 0:
        L = 1  # avoid empty set
    return sorted_idx[:L]


def evaluate_raps(
    calib_probs: np.ndarray,
    calib_labels: np.ndarray,
    eval_probs: np.ndarray,
    eval_labels: np.ndarray,
    alpha: float,
    k_reg: int = 5,
    lam: float = 0.1,
) -> Tuple[float, float, float]:
    """
    Returns (coverage, avg_size, tau_hat)
    """
    E = raps_calibration_scores(calib_probs, calib_labels, k_reg, lam)
    tau_hat = conformal_quantile(E, alpha)
    n = eval_probs.shape[0]
    correct = 0
    total_size = 0.0
    for i in range(n):
        p = eval_probs[i]
        y = eval_labels[i]
        S = raps_prediction_set(p, tau_hat, k_reg, lam)
        total_size += len(S)
        if y in S:
            correct += 1
    coverage = correct / n
    avg_size = total_size / n
    return coverage, avg_size, tau_hat


# Convenience wrapper for logits
def evaluate_all_methods_from_logits(
    calib_logits: np.ndarray,
    calib_labels: np.ndarray,
    eval_logits: np.ndarray,
    eval_labels: np.ndarray,
    alpha: float,
    temperature: Optional[float] = None,
    raps_k_reg: int = 5,
    raps_lambda: float = 0.1,
) -> Dict[str, Dict[str, float]]:

    if temperature is None:
        # Fit T on calibration logits
        temperature = platt_scale_temperature(calib_logits, calib_labels)

    calib_probs = logits_to_probs(calib_logits, temperature)
    eval_probs = logits_to_probs(eval_logits, temperature)

    cov_naive, size_naive = evaluate_naive(eval_probs, eval_labels, alpha)
    cov_aps, size_aps, tau_aps = evaluate_aps(
        calib_probs, calib_labels, eval_probs, eval_labels, alpha
    )
    cov_raps, size_raps, tau_raps = evaluate_raps(
        calib_probs,
        calib_labels,
        eval_probs,
        eval_labels,
        alpha,
        k_reg=raps_k_reg,
        lam=raps_lambda,
    )

    return {
        "Naive": {"coverage": cov_naive, "size": size_naive},
        "APS": {"coverage": cov_aps, "size": size_aps, "tau": tau_aps},
        "RAPS": {"coverage": cov_raps, "size": size_raps, "tau": tau_raps},
        "temperature": temperature,
    }
