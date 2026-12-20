"""Weak-form & finite-difference SINDy with closed-form Bayesian ARD (Sparse Bayesian Learning)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import simpson

from boed_sindy.systems import PolynomialLibrary


@dataclass
class Trajectory:
    t: np.ndarray  # (T,)
    x: np.ndarray  # (T, D) observed (possibly noisy)
    u: np.ndarray  # (T, D) known external forcing


@dataclass
class SparsePosterior:
    """Closed-form Gaussian posterior over sparse ODE coefficients Xi (P, D)."""

    mean: np.ndarray  # (P, D) sparse point estimate
    covs: list[np.ndarray]  # list of D covariance matrices, each (P, P)
    alphas: np.ndarray  # (P, D) ARD precisions
    noise_vars: np.ndarray  # (D,) estimated weak-form residual variance per state
    support: np.ndarray  # (P, D) bool active term mask

    def sample_xi(self, n_samples: int, rng: np.random.Generator) -> list[np.ndarray]:
        """Draw sparse posterior coefficient matrices Xi^(m) via exact Cholesky sampling."""
        p, d = self.mean.shape
        out = [np.zeros((p, d), dtype=np.float64) for _ in range(n_samples)]
        for i in range(d):
            act = np.nonzero(self.support[:, i])[0]
            if act.size == 0:
                continue
            mu_a = self.mean[act, i]
            cov_a = self.covs[i][np.ix_(act, act)]
            cov_a = 0.5 * (cov_a + cov_a.T) + 1e-10 * np.eye(act.size)
            draws = rng.multivariate_normal(mu_a, cov_a, size=n_samples)
            for m in range(n_samples):
                out[m][act, i] = draws[m]
        return out


def build_weak_form_system(
    trajs: list[Trajectory],
    lib: PolynomialLibrary,
    window_pts: int = 16,
    stride: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble weak-form integral regression system (Phi, Y) via integration by parts.

    Uses smooth compactly-supported test function phi(tau) = sin^2(pi * tau) on [0, 1]
    (phi(0) = phi(1) = 0, so boundary terms vanish identically!):
        -int phi'(t) x_i(t) dt - int phi(t) u_i(t) dt = sum_j xi_{ji} int phi(t) theta_j(x(t)) dt
    """
    phi_rows = []
    y_rows = []

    for tr in trajs:
        t = tr.t
        x = tr.x
        u = tr.u
        if not np.all(np.isfinite(x)) or len(t) < window_pts + 2:
            continue
        theta = lib.evaluate(x)
        n_t = len(t)
        w = min(window_pts, n_t)
        tau = np.linspace(0.0, 1.0, w)
        # Compactly supported C^1 bump: phi(0)=phi(1)=phi'(0)=phi'(1)=0.
        test_v = np.sin(np.pi * tau) ** 2
        dtest_dtau = np.pi * np.sin(2.0 * np.pi * tau)

        for start in range(0, n_t - w + 1, stride):
            end = start + w
            tw = t[start:end]
            dt_win = float(tw[-1] - tw[0])
            if dt_win <= 1e-9:
                continue
            dtest_dt = dtest_dtau / dt_win
            # Trapezoidal weights scaled to window time span.
            xw = x[start:end]
            uw = u[start:end]
            thw = theta[start:end]

            # RHS: int phi(t) theta(x(t)) dt  (P,) using O(h^4) Simpson quadrature.
            phi_row = simpson(thw * test_v[:, None], x=tw, axis=0)
            # LHS: -int phi'(t) x(t) dt - int phi(t) u(t) dt  (D,)
            y_row = -simpson(xw * dtest_dt[:, None], x=tw, axis=0) - simpson(
                uw * test_v[:, None], x=tw, axis=0
            )
            if np.all(np.isfinite(phi_row)) and np.all(np.isfinite(y_row)):
                phi_rows.append(phi_row)
                y_rows.append(y_row)

    if not phi_rows:
        return np.zeros((0, lib.n_terms)), np.zeros((0, lib.dim))
    return np.stack(phi_rows, axis=0), np.stack(y_rows, axis=0)


def build_fd_system(
    trajs: list[Trajectory],
    lib: PolynomialLibrary,
) -> tuple[np.ndarray, np.ndarray]:
    """Standard finite-difference SINDy system (Phi, Y) for noise-sensitivity ablation."""
    phi_rows = []
    y_rows = []
    for tr in trajs:
        if not np.all(np.isfinite(tr.x)) or len(tr.t) < 5:
            continue
        dx_dt = np.gradient(tr.x, tr.t, axis=0) - tr.u
        th = lib.evaluate(tr.x)
        phi_rows.append(th[1:-1])
        y_rows.append(dx_dt[1:-1])
    if not phi_rows:
        return np.zeros((0, lib.n_terms)), np.zeros((0, lib.dim))
    return np.vstack(phi_rows), np.vstack(y_rows)


def fit_stlsq(
    phi: np.ndarray,
    y: np.ndarray,
    threshold: float = 0.08,
    ridge: float = 1e-4,
    n_iters: int = 10,
) -> np.ndarray:
    """Sequential Thresholded Least Squares (Brunton et al. 2016)."""
    n, p = phi.shape
    d = y.shape[1]
    if n < 2:
        return np.zeros((p, d), dtype=np.float64)
    col_norm = np.maximum(np.linalg.norm(phi, axis=0), 1e-8)
    phi_s = phi / col_norm[None, :]
    xi = np.linalg.lstsq(phi_s.T @ phi_s + ridge * np.eye(p), phi_s.T @ y, rcond=None)[0]
    xi = xi / col_norm[:, None]

    for _ in range(n_iters):
        small = np.abs(xi) < threshold
        xi[small] = 0.0
        for i in range(d):
            big = ~small[:, i]
            if not np.any(big):
                continue
            ps = phi[:, big]
            reg = ridge * np.eye(int(big.sum()))
            xi[big, i] = np.linalg.solve(ps.T @ ps + reg, ps.T @ y[:, i])
    return xi


def fit_ard_sindy(
    phi: np.ndarray,
    y: np.ndarray,
    max_iter: int = 60,
    alpha_prune: float = 1e4,
    min_coef_mag: float = 0.05,
    prior_alpha: float = 1.0,
) -> SparsePosterior:
    """Fit Sparse Bayesian Learning / MacKay ARD per state variable in closed form.

    Normalizes columns internally for numerical conditioning, then rescales mean and covariance
    back to physical coefficient units.
    """
    n, p = phi.shape
    d = y.shape[1]
    if n < 3:
        cov0 = np.eye(p) / max(prior_alpha, 1e-6)
        return SparsePosterior(
            mean=np.zeros((p, d), dtype=np.float64),
            covs=[cov0.copy() for _ in range(d)],
            alphas=np.full((p, d), prior_alpha, dtype=np.float64),
            noise_vars=np.ones(d, dtype=np.float64),
            support=np.zeros((p, d), dtype=bool),
        )

    col_scale = np.maximum(np.std(phi, axis=0), 1e-6)
    # Guard constant column ("1") whose std is 0.
    col_norm = np.maximum(np.linalg.norm(phi, axis=0) / np.sqrt(max(n, 1)), 1e-6)
    scale = np.where(col_scale < 1e-5, col_norm, col_scale)
    phi_s = phi / scale[None, :]

    mean_out = np.zeros((p, d), dtype=np.float64)
    covs_out: list[np.ndarray] = []
    alphas_out = np.full((p, d), alpha_prune, dtype=np.float64)
    noise_vars = np.zeros(d, dtype=np.float64)
    support = np.zeros((p, d), dtype=bool)

    for i in range(d):
        yi = y[:, i]
        y_var = max(float(np.var(yi)), 1e-6)
        beta = 1.0 / (0.05 * y_var)  # inverse noise variance
        alphas = np.full(p, prior_alpha, dtype=np.float64)
        active = np.ones(p, dtype=bool)

        mu_s = np.zeros(p, dtype=np.float64)
        sig_s = np.eye(p, dtype=np.float64) * 1e-2

        for _ in range(max_iter):
            act_idx = np.nonzero(active)[0]
            if act_idx.size == 0:
                break
            pa = phi_s[:, act_idx]
            aa = alphas[act_idx]
            prec = beta * (pa.T @ pa) + np.diag(aa)
            prec = 0.5 * (prec + prec.T)
            try:
                sig_a = np.linalg.inv(prec)
            except np.linalg.LinAlgError:
                sig_a = np.linalg.pinv(prec)
            mu_a = beta * (sig_a @ (pa.T @ yi))
            gamma = np.clip(1.0 - aa * np.diag(sig_a), 0.0, 1.0)

            mu_s[:] = 0.0
            mu_s[act_idx] = mu_a
            new_alphas = np.where(mu_a * mu_a > 1e-12, gamma / (mu_a * mu_a), alpha_prune * 10.0)
            alphas[act_idx] = np.clip(new_alphas, 1e-4, alpha_prune * 100.0)
            # Prune irrelevant basis terms.
            active[act_idx] = alphas[act_idx] < alpha_prune

            resid = yi - pa @ mu_a
            denom = max(n - float(np.sum(gamma)), 1.0)
            new_beta = denom / max(float(resid @ resid), 1e-10)
            new_beta = float(np.clip(new_beta, 1e-2 / y_var, 1e6 / y_var))
            if abs(new_beta - beta) / max(beta, 1e-8) < 1e-3 and act_idx.size == int(active.sum()):
                beta = new_beta
                break
            beta = new_beta

        # Recompute final covariance on surviving support (keeping mild prior precision on inactive).
        act_idx = np.nonzero(active)[0]
        inv_scale = 1.0 / scale
        if act_idx.size > 0:
            pa = phi_s[:, act_idx]
            aa = alphas[act_idx]
            prec = beta * (pa.T @ pa) + np.diag(aa)
            try:
                sig_a = np.linalg.inv(prec)
            except np.linalg.LinAlgError:
                sig_a = np.linalg.pinv(prec)
            mu_a = beta * (sig_a @ (pa.T @ yi))
            mu_phys = mu_a * inv_scale[act_idx]
            # Final tiny physical magnitude prune for clean causal graphs.
            keep = np.abs(mu_phys) >= min_coef_mag
            act_keep = act_idx[keep]
            if act_keep.size > 0:
                pk = phi_s[:, act_keep]
                ak = alphas[act_keep]
                sig_k = np.linalg.inv(beta * (pk.T @ pk) + np.diag(ak) + 1e-9 * np.eye(act_keep.size))
                mu_k = beta * (sig_k @ (pk.T @ yi))
                mean_out[act_keep, i] = mu_k * inv_scale[act_keep]
                sig_s = np.zeros((p, p), dtype=np.float64)
                s_k = inv_scale[act_keep]
                sig_s[np.ix_(act_keep, act_keep)] = sig_k * (s_k[:, None] * s_k[None, :])
                support[act_keep, i] = True
            else:
                sig_s = np.eye(p, dtype=np.float64) * 1e-6
        else:
            sig_s = np.eye(p, dtype=np.float64) * 1e-6

        covs_out.append(sig_s)
        alphas_out[:, i] = alphas
        noise_vars[i] = 1.0 / max(beta, 1e-8)

    return SparsePosterior(
        mean=mean_out,
        covs=covs_out,
        alphas=alphas_out,
        noise_vars=noise_vars,
        support=support,
    )


def adjacency_from_xi(xi: np.ndarray, lib: PolynomialLibrary, tol: float = 1e-6) -> np.ndarray:
    adj = np.zeros((lib.dim, lib.dim), dtype=bool)
    for out_i in range(lib.dim):
        active = np.abs(xi[:, out_i]) > tol
        if np.any(active):
            adj[out_i, :] = np.any(lib.var_mask[active, :], axis=0)
    return adj


def evaluate_discovery(
    xi_hat: np.ndarray,
    sys_true_xi: np.ndarray | None,
    sys_true_adj: np.ndarray,
    lib: PolynomialLibrary,
    tol: float = 0.05,
) -> dict[str, float]:
    """Compute term-level F1, coefficient error, and directed graph Structural Hamming Distance."""
    adj_hat = adjacency_from_xi(xi_hat, lib, tol=tol)
    shd = int(np.sum(adj_hat != sys_true_adj))
    tp_g = int(np.sum(adj_hat & sys_true_adj))
    fp_g = int(np.sum(adj_hat & ~sys_true_adj))
    fn_g = int(np.sum(~adj_hat & sys_true_adj))
    graph_f1 = (2.0 * tp_g) / max(2 * tp_g + fp_g + fn_g, 1)

    res: dict[str, float] = {
        "graph_f1": float(graph_f1),
        "shd": float(shd),
        "term_f1": float("nan"),
        "coef_rel_err": float("nan"),
    }
    if sys_true_xi is not None:
        s_hat = np.abs(xi_hat) > tol
        s_true = np.abs(sys_true_xi) > 1e-8
        tp = int(np.sum(s_hat & s_true))
        fp = int(np.sum(s_hat & ~s_true))
        fn = int(np.sum(~s_hat & s_true))
        res["term_f1"] = float((2.0 * tp) / max(2 * tp + fp + fn, 1))
        denom = float(np.linalg.norm(sys_true_xi))
        res["coef_rel_err"] = float(np.linalg.norm(xi_hat - sys_true_xi) / max(denom, 1e-8))
    return res
