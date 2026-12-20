"""Ground-truth nonlinear ODE dynamical systems, polynomial libraries, and intervention spaces."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class PolynomialLibrary:
    """Multivariate polynomial library Theta(x) up to total degree `degree`."""

    dim: int
    degree: int
    exponents: tuple[tuple[int, ...], ...]
    names: tuple[str, ...]
    # var_mask[j, k] = True iff term j depends on variable x_k
    var_mask: np.ndarray

    @classmethod
    def build(cls, dim: int, degree: int = 2, state_names: tuple[str, ...] | None = None) -> PolynomialLibrary:
        labels = state_names or tuple(f"x{i}" for i in range(dim))
        exps: list[tuple[int, ...]] = []
        names: list[str] = []
        for d in range(0, degree + 1):
            for combo in combinations_with_replacement(range(dim), d):
                cnt = [0] * dim
                for idx in combo:
                    cnt[idx] += 1
                exps.append(tuple(cnt))
                if d == 0:
                    names.append("1")
                else:
                    parts = []
                    for i, p in enumerate(cnt):
                        if p == 1:
                            parts.append(labels[i])
                        elif p > 1:
                            parts.append(f"{labels[i]}^{p}")
                    names.append("*".join(parts))
        mask = np.array([[e[k] > 0 for k in range(dim)] for e in exps], dtype=bool)
        return cls(
            dim=dim,
            degree=degree,
            exponents=tuple(exps),
            names=tuple(names),
            var_mask=mask,
        )

    @property
    def n_terms(self) -> int:
        return len(self.exponents)

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        """Evaluate library matrix on states x of shape (T, dim) -> (T, n_terms)."""
        t_len = x.shape[0]
        theta = np.ones((t_len, self.n_terms), dtype=np.float64)
        for j, exp in enumerate(self.exponents):
            for k, p in enumerate(exp):
                if p == 1:
                    theta[:, j] *= x[:, k]
                elif p > 1:
                    theta[:, j] *= x[:, k] ** p
        return theta


@dataclass(frozen=True)
class Intervention:
    """A single perturbation experiment applied to an ODE system."""

    name: str
    kind: str  # "baseline", "knockdown", "pulse", "ic_kick"
    target_node: int  # -1 for baseline
    x0: np.ndarray
    u_const: np.ndarray  # constant forcing applied during [t_on, t_off]
    t_on: float = 0.0
    t_off: float = 0.0
    damp_node: int = -1
    damp_factor: float = 0.0

    def forcing(self, t: float, x: np.ndarray) -> np.ndarray:
        u = np.zeros_like(x)
        if self.t_off > self.t_on:
            # Smooth C^inf gating envelope avoids discontinuous step quadrature error.
            w = max(0.04 * (self.t_off - self.t_on), 0.03)
            g_on = 0.5 * (1.0 + np.tanh((t - self.t_on) / w))
            g_off = 0.5 * (1.0 + np.tanh((self.t_off - t) / w))
            gate = float(g_on * g_off)
            if np.any(self.u_const != 0.0):
                u = u + gate * self.u_const
            if self.damp_node >= 0:
                u[self.damp_node] -= gate * self.damp_factor * x[self.damp_node]
        return u


@dataclass
class ODESystem:
    """Specification of a dynamical system with exact ground-truth sparse matrix (when polynomial)."""

    name: str
    dim: int
    state_names: tuple[str, ...]
    library: PolynomialLibrary
    true_xi: np.ndarray | None  # (n_terms, dim), None if misspecified (non-polynomial)
    true_adj: np.ndarray  # (dim, dim) bool, adj[i, j] = True iff x_j drives dx_i/dt
    x0_base: np.ndarray
    t_span: tuple[float, float]
    dt: float
    noise_std: float
    clip_bound: float
    is_misspecified: bool
    _rhs_override: Any = None

    def rhs(self, t: float, x: np.ndarray, interv: Intervention | None = None) -> np.ndarray:
        if self._rhs_override is not None:
            dx = self._rhs_override(t, x)
        else:
            assert self.true_xi is not None
            theta = self.library.evaluate(x[None, :])[0]
            dx = theta @ self.true_xi
        if interv is not None:
            dx = dx + interv.forcing(t, x)
        return dx

    def t_eval(self) -> np.ndarray:
        n = int(round((self.t_span[1] - self.t_span[0]) / self.dt)) + 1
        return np.linspace(self.t_span[0], self.t_span[1], n)

    def simulate(
        self,
        interv: Intervention,
        rng: np.random.Generator | None = None,
        noise_std: float | None = None,
        xi_override: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Simulate intervention trajectory. Returns (t, x_noisy (T, D), u_grid (T, D))."""
        t_grid = self.t_eval()

        def f(t: float, x: np.ndarray) -> np.ndarray:
            if np.max(np.abs(x)) > self.clip_bound * 4.0:
                return np.zeros_like(x)
            if xi_override is not None:
                th = self.library.evaluate(x[None, :])[0]
                dx = th @ xi_override + interv.forcing(t, x)
            else:
                dx = self.rhs(t, x, interv)
            return dx

        sol = solve_ivp(
            f,
            self.t_span,
            interv.x0,
            t_eval=t_grid,
            method="RK45",
            rtol=1e-6,
            atol=1e-8,
        )
        if not sol.success or sol.y.shape[1] != len(t_grid) or not np.all(np.isfinite(sol.y)):
            # Cleanly fallback with bounded zeros marked via clip check in caller.
            x_clean = np.full((len(t_grid), self.dim), np.nan, dtype=np.float64)
        else:
            x_clean = sol.y.T

        u_grid = np.stack([interv.forcing(float(t), x_clean[idx]) if np.all(np.isfinite(x_clean[idx])) else np.zeros(self.dim) for idx, t in enumerate(t_grid)], axis=0)
        sigma = self.noise_std if noise_std is None else noise_std
        if rng is not None and sigma > 0.0 and np.all(np.isfinite(x_clean)):
            x_obs = x_clean + rng.normal(0.0, sigma, size=x_clean.shape)
        else:
            x_obs = x_clean.copy()
        return t_grid, x_obs, u_grid

    def baseline_intervention(self) -> Intervention:
        return Intervention(
            name="baseline",
            kind="baseline",
            target_node=-1,
            x0=self.x0_base.copy(),
            u_const=np.zeros(self.dim),
        )

    def candidate_interventions(self) -> list[Intervention]:
        """Generate structured pool of candidate perturbation experiments per node."""
        cands: list[Intervention] = []
        t0, t1 = self.t_span
        dur = t1 - t0
        scale = np.maximum(np.abs(self.x0_base), 0.8)

        for i in range(self.dim):
            # 1. Single-node initial-condition kick (up)
            x_up = self.x0_base.copy()
            x_up[i] += 1.4 * scale[i]
            cands.append(
                Intervention(
                    name=f"kick+_{self.state_names[i]}",
                    kind="ic_kick",
                    target_node=i,
                    x0=x_up,
                    u_const=np.zeros(self.dim),
                )
            )
            # 2. Single-node IC kick (down / suppression; keep positive for biological systems)
            x_dn = self.x0_base.copy()
            if self.name in ("lotka_volterra_3", "repressilator_misspec"):
                x_dn[i] = max(0.08, x_dn[i] * 0.25)
            else:
                x_dn[i] -= 1.4 * scale[i]
            cands.append(
                Intervention(
                    name=f"kick-_{self.state_names[i]}",
                    kind="ic_kick",
                    target_node=i,
                    x0=x_dn,
                    u_const=np.zeros(self.dim),
                )
            )
            # 3. Targeted step pulse midway through the trajectory
            u_p = np.zeros(self.dim)
            u_p[i] = 1.6 * scale[i]
            cands.append(
                Intervention(
                    name=f"pulse_{self.state_names[i]}",
                    kind="pulse",
                    target_node=i,
                    x0=self.x0_base.copy(),
                    u_const=u_p,
                    t_on=t0 + 0.15 * dur,
                    t_off=t0 + 0.55 * dur,
                )
            )
            # 4. Single-node knockdown (multiplicative inhibition -damp * x_i)
            cands.append(
                Intervention(
                    name=f"kd_{self.state_names[i]}",
                    kind="knockdown",
                    target_node=i,
                    x0=self.x0_base.copy(),
                    u_const=np.zeros(self.dim),
                    t_on=t0 + 0.05 * dur,
                    t_off=t0 + 0.70 * dur,
                    damp_node=i,
                    damp_factor=1.5,
                )
            )

        # Pairwise simultaneous kicks break symmetric multi-node collinearities.
        for i in range(self.dim):
            j = (i + 1) % self.dim
            x_pair = self.x0_base.copy()
            x_pair[i] += 1.2 * scale[i]
            if self.name in ("lotka_volterra_3", "repressilator_misspec"):
                x_pair[j] = max(0.1, x_pair[j] * 0.35)
            else:
                x_pair[j] -= 1.2 * scale[j]
            cands.append(
                Intervention(
                    name=f"pair_{self.state_names[i]}+{self.state_names[j]}-",
                    kind="ic_kick",
                    target_node=i,
                    x0=x_pair,
                    u_const=np.zeros(self.dim),
                )
            )
        return cands

    def ood_interventions(self) -> list[Intervention]:
        """Held-out unseen perturbations for generalization testing."""
        t0, t1 = self.t_span
        dur = t1 - t0
        scale = np.maximum(np.abs(self.x0_base), 0.8)
        oods = []
        for s in range(3):
            x_ood = self.x0_base.copy()
            for d in range(self.dim):
                x_ood[d] += (0.9 if (d + s) % 2 == 0 else -0.5) * scale[d]
                if self.name in ("lotka_volterra_3", "repressilator_misspec"):
                    x_ood[d] = max(0.15, x_ood[d])
            u_ood = np.zeros(self.dim)
            u_ood[s % self.dim] = -0.7 * scale[s % self.dim]
            oods.append(
                Intervention(
                    name=f"ood_{s}",
                    kind="pulse",
                    target_node=s % self.dim,
                    x0=x_ood,
                    u_const=u_ood,
                    t_on=t0 + 0.25 * dur,
                    t_off=t0 + 0.65 * dur,
                )
            )
        return oods


def _adj_from_xi(xi: np.ndarray, lib: PolynomialLibrary, tol: float = 1e-8) -> np.ndarray:
    adj = np.zeros((lib.dim, lib.dim), dtype=bool)
    for out_i in range(lib.dim):
        active = np.abs(xi[:, out_i]) > tol
        if np.any(active):
            adj[out_i, :] = np.any(lib.var_mask[active, :], axis=0)
    return adj


def _set_term(xi: np.ndarray, lib: PolynomialLibrary, out_i: int, name: str, val: float) -> None:
    idx = lib.names.index(name)
    xi[idx, out_i] = val


def make_system(name: str) -> ODESystem:
    """Instantiate one of the four benchmark nonlinear dynamical systems."""
    if name == "lotka_volterra_3":
        # 3-species tri-trophic food chain (producer x0 -> herbivore x1 -> apex predator x2).
        lib = PolynomialLibrary.build(3, degree=2, state_names=("P", "H", "A"))
        xi = np.zeros((lib.n_terms, 3), dtype=np.float64)
        _set_term(xi, lib, 0, "P", 1.2)
        _set_term(xi, lib, 0, "P^2", -0.25)
        _set_term(xi, lib, 0, "P*H", -0.8)
        _set_term(xi, lib, 1, "H", -0.7)
        _set_term(xi, lib, 1, "P*H", 0.65)
        _set_term(xi, lib, 1, "H*A", -0.6)
        _set_term(xi, lib, 2, "A", -0.8)
        _set_term(xi, lib, 2, "H*A", 0.55)
        return ODESystem(
            name=name,
            dim=3,
            state_names=("P", "H", "A"),
            library=lib,
            true_xi=xi,
            true_adj=_adj_from_xi(xi, lib),
            x0_base=np.array([1.2, 0.9, 0.7]),
            t_span=(0.0, 5.0),
            dt=0.05,
            noise_std=0.02,
            clip_bound=12.0,
            is_misspecified=False,
        )

    if name == "lorenz":
        # Scaled Lorenz attractor (states divided by 10 so polynomial terms are O(1)).
        lib = PolynomialLibrary.build(3, degree=2, state_names=("x", "y", "z"))
        xi = np.zeros((lib.n_terms, 3), dtype=np.float64)
        # dx/dt = 10*(y-x)
        _set_term(xi, lib, 0, "x", -10.0)
        _set_term(xi, lib, 0, "y", 10.0)
        # dy/dt = 28*x - y - 10*x*z  (scaled by s=10)
        _set_term(xi, lib, 1, "x", 28.0)
        _set_term(xi, lib, 1, "y", -1.0)
        _set_term(xi, lib, 1, "x*z", -10.0)
        # dz/dt = 10*x*y - (8/3)*z
        _set_term(xi, lib, 2, "x*y", 10.0)
        _set_term(xi, lib, 2, "z", -8.0 / 3.0)
        return ODESystem(
            name=name,
            dim=3,
            state_names=("x", "y", "z"),
            library=lib,
            true_xi=xi,
            true_adj=_adj_from_xi(xi, lib),
            x0_base=np.array([0.1, 0.0, 0.15]),
            t_span=(0.0, 1.8),
            dt=0.015,
            noise_std=0.025,
            clip_bound=12.0,
            is_misspecified=False,
        )

    if name == "gene_circuit_5":
        # 5-node sparse nonlinear regulatory ODE network (21 degree-2 terms x 5 = 105 params, only 14 active!).
        names = ("G1", "G2", "G3", "G4", "G5")
        lib = PolynomialLibrary.build(5, degree=2, state_names=names)
        xi = np.zeros((lib.n_terms, 5), dtype=np.float64)
        # Cyclic activation/inhibition + nonlinear cross-regulation
        _set_term(xi, lib, 0, "G1", -1.0)
        _set_term(xi, lib, 0, "G2", 0.9)
        _set_term(xi, lib, 0, "G5^2", -0.45)

        _set_term(xi, lib, 1, "G2", -1.1)
        _set_term(xi, lib, 1, "G1*G3", 0.85)
        _set_term(xi, lib, 1, "G4", -0.6)

        _set_term(xi, lib, 2, "G3", -0.95)
        _set_term(xi, lib, 2, "G2", 0.8)
        _set_term(xi, lib, 2, "G1*G2", -0.4)

        _set_term(xi, lib, 3, "G4", -1.05)
        _set_term(xi, lib, 3, "G3", 0.95)
        _set_term(xi, lib, 3, "G5", 0.5)

        _set_term(xi, lib, 4, "G5", -0.9)
        _set_term(xi, lib, 4, "G4^2", 0.55)
        _set_term(xi, lib, 4, "G1", -0.65)
        return ODESystem(
            name=name,
            dim=5,
            state_names=names,
            library=lib,
            true_xi=xi,
            true_adj=_adj_from_xi(xi, lib),
            x0_base=np.array([0.8, 0.2, -0.3, 0.5, -0.4]),
            t_span=(0.0, 4.0),
            dt=0.05,
            noise_std=0.02,
            clip_bound=10.0,
            is_misspecified=False,
        )

    if name == "repressilator_misspec":
        # Classic 3-gene synthetic repressilator (Hill kinetics — NOT in polynomial library!).
        names = ("A", "B", "C")
        lib = PolynomialLibrary.build(3, degree=3, state_names=names)
        alpha = 4.0
        n_hill = 2.0

        def _rep_rhs(_t: float, x: np.ndarray) -> np.ndarray:
            xp = np.maximum(x, 0.0)
            return np.array(
                [
                    alpha / (1.0 + xp[2] ** n_hill) - xp[0],
                    alpha / (1.0 + xp[0] ** n_hill) - xp[1],
                    alpha / (1.0 + xp[1] ** n_hill) - xp[2],
                ],
                dtype=np.float64,
            )

        # True directed graph: A <- {A, C}, B <- {B, A}, C <- {C, B}
        adj = np.array(
            [
                [True, False, True],
                [True, True, False],
                [False, True, True],
            ],
            dtype=bool,
        )
        return ODESystem(
            name=name,
            dim=3,
            state_names=names,
            library=lib,
            true_xi=None,
            true_adj=adj,
            x0_base=np.array([2.2, 0.5, 0.8]),
            t_span=(0.0, 8.0),
            dt=0.08,
            noise_std=0.02,
            clip_bound=12.0,
            is_misspecified=True,
            _rhs_override=_rep_rhs,
        )

    raise ValueError(f"Unknown ODE system: {name!r}")


ALL_SYSTEMS: tuple[str, ...] = ("lotka_volterra_3", "lorenz", "gene_circuit_5", "repressilator_misspec")
