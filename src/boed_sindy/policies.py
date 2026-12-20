"""Active experiment-selection policies: passive, random, D-optimal, max-variance, and BOED-EIG."""

from __future__ import annotations

import numpy as np

from boed_sindy.sindy import SparsePosterior, Trajectory, build_weak_form_system
from boed_sindy.systems import Intervention, ODESystem

POLICIES: tuple[str, ...] = ("passive", "random", "d_optimal", "max_variance", "boed_eig")


def _safe_logdet(mat: np.ndarray) -> float:
    sign, ld = np.linalg.slogdet(0.5 * (mat + mat.T))
    return float(ld) if sign > 0.0 else -1e9


def score_candidate_d_optimal(
    system: ODESystem,
    posterior: SparsePosterior,
    cand: Intervention,
) -> float:
    """Classical Fisher Information D-optimal criterion using ensemble-mean predicted design matrix."""
    t, x_pred, u = system.simulate(cand, rng=None, noise_std=0.0, xi_override=posterior.mean)
    if not np.all(np.isfinite(x_pred)) or np.max(np.abs(x_pred)) > system.clip_bound * 1.5:
        # Unstable/divergent predictions under current mean model are still informative! Return bounded fallback.
        return -1e3
    phi_c, _ = build_weak_form_system([Trajectory(t, x_pred, u)], system.library)
    if phi_c.shape[0] == 0:
        return -1e3
    total = 0.0
    for i in range(system.dim):
        # Gain in log-det of precision on currently supported + candidate-active terms
        sig2 = max(float(posterior.noise_vars[i]), 1e-5)
        cov = posterior.covs[i]
        act = np.nonzero(posterior.support[:, i])[0]
        if act.size == 0:
            # Explore full feature space when empty support.
            mat = np.eye(system.library.n_terms) + (phi_c.T @ phi_c) / sig2
        else:
            pa = phi_c[:, act]
            ca = cov[np.ix_(act, act)]
            mat = np.eye(act.size) + (ca @ (pa.T @ pa)) / sig2
        total += 0.5 * _safe_logdet(mat)
    return total


def score_candidate_ensemble(
    system: ODESystem,
    posterior: SparsePosterior,
    xi_draws: list[np.ndarray],
    cand: Intervention,
    mode: str,
) -> float:
    """Score candidate intervention via ensemble mutual information (BOED-EIG) or variance.

    - boed_eig: combines (a) Gaussian mutual information over ensemble predicted trajectories
      0.5 * log det(I + Sigma_y / sigma^2) capturing correlated multi-step model disagreement,
      and (b) linearized weak-form Fisher EIG over ALL basis terms (preventing blind spots when
      a term is momentarily pruned from the active support).
    - max_variance: naive trace/sum of predictive trajectory variances (ignores correlations).
    """
    ys = []
    valid_phi = []
    for xi_m in xi_draws:
        t, x_m, u_m = system.simulate(cand, rng=None, noise_std=0.0, xi_override=xi_m)
        if not np.all(np.isfinite(x_m)) or np.max(np.abs(x_m)) > system.clip_bound * 2.0:
            continue
        # Subsample time to keep covariance matrix compact and well-conditioned.
        ys.append(x_m[::4].ravel())
        if len(valid_phi) < 4:
            p_m, _ = build_weak_form_system([Trajectory(t, x_m, u_m)], system.library)
            if p_m.shape[0] > 0:
                valid_phi.append(p_m)

    if len(ys) < 2:
        # High epistemic disagreement / instability means the current posterior strongly diverges here.
        return 50.0 if mode == "boed_eig" else 100.0

    Y = np.stack(ys, axis=0)  # (M_valid, T_sub * D)
    yc = Y - Y.mean(axis=0, keepdims=True)
    if mode == "max_variance":
        return float(np.mean(np.sum(yc * yc, axis=1)))

    # Exact dual-matrix trick: det(I + (1/(M*s^2)) Yc^T Yc) = det(I + (1/(M*s^2)) Yc Yc^T)!
    m_v = Y.shape[0]
    noise_var = max(system.noise_std**2, 1e-5) * 4.0  # slight smoothing for ensemble variance
    gram = (yc @ yc.T) / (m_v * noise_var)
    eig_traj = 0.5 * _safe_logdet(np.eye(m_v) + gram)

    # Weak-form structural exploration term: rewards probing unexcited library directions.
    eig_struct = 0.0
    if valid_phi:
        phi_avg = valid_phi[0]
        # Normalized log-det information gain across ALL library terms (prevents missing zeroed edges).
        gram_p = (phi_avg.T @ phi_avg) / max(float(phi_avg.shape[0]), 1.0)
        eig_struct = 0.25 * _safe_logdet(np.eye(system.library.n_terms) + gram_p)
    return eig_traj + eig_struct


def select_next_intervention(
    policy: str,
    system: ODESystem,
    posterior: SparsePosterior,
    candidates: list[Intervention],
    used_indices: set[int],
    rng: np.random.Generator,
    n_ensemble: int = 12,
) -> tuple[int, Intervention, list[float]]:
    """Select next experiment from candidates. Returns (cand_idx, intervention, all_scores)."""
    if policy == "passive":
        return -1, system.baseline_intervention(), []

    available = [i for i in range(len(candidates)) if i not in used_indices]
    if not available:
        available = list(range(len(candidates)))

    if policy == "random":
        pick = int(rng.choice(available))
        return pick, candidates[pick], []

    scores = [float("-inf")] * len(candidates)
    if policy == "d_optimal":
        for i in available:
            scores[i] = score_candidate_d_optimal(system, posterior, candidates[i])
    elif policy in ("max_variance", "boed_eig"):
        xi_draws = posterior.sample_xi(n_ensemble, rng)
        for i in available:
            scores[i] = score_candidate_ensemble(system, posterior, xi_draws, candidates[i], mode=policy)
    else:
        raise ValueError(f"Unknown policy: {policy!r}")

    best_idx = max(available, key=lambda idx: scores[idx])
    return best_idx, candidates[best_idx], scores
