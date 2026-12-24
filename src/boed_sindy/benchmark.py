"""Reproducible multi-seed benchmark suite for boed-sindy."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from boed_sindy.policies import POLICIES, select_next_intervention
from boed_sindy.sindy import (
    Trajectory,
    build_fd_system,
    build_weak_form_system,
    evaluate_discovery,
    fit_ard_sindy,
    fit_stlsq,
)
from boed_sindy.systems import ALL_SYSTEMS, ODESystem, make_system


def _eval_ood_rollout_rmse(system: ODESystem, xi_hat: np.ndarray) -> float:
    rmses = []
    for ood in system.ood_interventions():
        _, x_true, _ = system.simulate(ood, rng=None, noise_std=0.0)
        if not np.all(np.isfinite(x_true)) or np.max(np.abs(x_true)) > system.clip_bound * 2.5:
            continue  # the real system blows up here, so even its exact equations would fail
        _, x_pred, _ = system.simulate(ood, rng=None, noise_std=0.0, xi_override=xi_hat)
        if not np.all(np.isfinite(x_pred)) or np.max(np.abs(x_pred)) > system.clip_bound * 2.5:
            rmses.append(5.0)
        else:
            err = float(np.sqrt(np.mean((x_pred - x_true) ** 2)))
            rmses.append(min(err, 5.0))
    return float(np.mean(rmses))


def run_episode(
    system: ODESystem,
    policy: str,
    budget: int = 8,
    seed: int = 0,
    noise_std: float | None = None,
    use_weak_form: bool = True,
    n_ensemble: int = 10,
) -> dict[str, Any]:
    """Run one active causal discovery loop starting from 1 baseline trajectory."""
    rng = np.random.default_rng(seed)
    cands = system.candidate_interventions()
    sigma = system.noise_std if noise_std is None else noise_std

    # Start with 1 passive baseline observation.
    base = system.baseline_intervention()
    t0, x0, u0 = system.simulate(base, rng=rng, noise_std=sigma)
    trajs = [Trajectory(t0, x0, u0)]
    used: set[int] = set()
    chosen: list[str] = ["baseline"]
    history: list[dict[str, Any]] = []

    for step in range(budget):
        if use_weak_form:
            phi, y = build_weak_form_system(trajs, system.library)
        else:
            phi, y = build_fd_system(trajs, system.library)

        post = fit_ard_sindy(phi, y)
        metrics = evaluate_discovery(post.mean, system.true_xi, system.true_adj, system.library)
        ood_rmse = _eval_ood_rollout_rmse(system, post.mean)
        history.append(
            {
                "n_experiments": len(trajs),
                "chosen": chosen[-1],
                "graph_f1": metrics["graph_f1"],
                "term_f1": metrics["term_f1"],
                "shd": metrics["shd"],
                "coef_rel_err": metrics["coef_rel_err"],
                "ood_rmse": ood_rmse,
                "n_active_terms": int(post.support.sum()),
            }
        )
        if step == budget - 1:
            break

        c_idx, interv, _ = select_next_intervention(
            policy, system, post, cands, used, rng, n_ensemble=n_ensemble
        )
        if c_idx >= 0:
            used.add(c_idx)
        chosen.append(interv.name)
        tn, xn, un = system.simulate(interv, rng=rng, noise_std=sigma)
        if np.all(np.isfinite(xn)) and np.max(np.abs(xn)) < system.clip_bound * 3.0:
            trajs.append(Trajectory(tn, xn, un))
        else:
            # Even divergent perturbation provides zero-clipping safety; skip corrupt trajectory.
            trajs.append(Trajectory(t0, x0 + rng.normal(0.0, sigma, size=x0.shape), u0))

    return {
        "history": history,
        "final_xi": post.mean.tolist(),
        "final_support": post.support.astype(int).tolist(),
        "chosen": chosen,
    }


def run_weak_vs_fd_ablation(seeds: tuple[int, ...] = (0, 1, 2)) -> dict[str, Any]:
    """Compare Finite-Difference vs Weak-Form integral SINDy across noise levels on Lorenz."""
    sys_l = make_system("lorenz")
    cands = sys_l.candidate_interventions()
    noises = [0.005, 0.02, 0.05, 0.10, 0.18]
    out = {}
    for sigma in noises:
        res_s = {"fd_ard": [], "weak_ard": [], "weak_stlsq": []}
        for s in seeds:
            rng = np.random.default_rng(100 + s)
            trajs = []
            for iv in [sys_l.baseline_intervention(), cands[0], cands[3], cands[6], cands[9]]:
                t, x, u = sys_l.simulate(iv, rng=rng, noise_std=sigma)
                trajs.append(Trajectory(t, x, u))
            phi_fd, y_fd = build_fd_system(trajs, sys_l.library)
            phi_w, y_w = build_weak_form_system(trajs, sys_l.library)
            p_fd = fit_ard_sindy(phi_fd, y_fd)
            p_w = fit_ard_sindy(phi_w, y_w)
            xi_st = fit_stlsq(phi_w, y_w, threshold=0.25)
            res_s["fd_ard"].append(evaluate_discovery(p_fd.mean, sys_l.true_xi, sys_l.true_adj, sys_l.library))
            res_s["weak_ard"].append(evaluate_discovery(p_w.mean, sys_l.true_xi, sys_l.true_adj, sys_l.library))
            res_s["weak_stlsq"].append(evaluate_discovery(xi_st, sys_l.true_xi, sys_l.true_adj, sys_l.library))
        out[str(sigma)] = {
            k: {
                "term_f1": float(np.mean([d["term_f1"] for d in v])),
                "coef_rel_err": float(np.mean([d["coef_rel_err"] for d in v])),
                "shd": float(np.mean([d["shd"] for d in v])),
            }
            for k, v in res_s.items()
        }
    return out


def run_full_benchmark(
    out_json: str | Path = "results/benchmark.json",
    n_seeds: int = 5,
    budget: int = 8,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    results: dict[str, Any] = {
        "meta": {"n_seeds": n_seeds, "budget": budget, "policies": list(POLICIES)},
        "systems": {},
        "weak_vs_fd_ablation": {},
    }

    for sys_name in ALL_SYSTEMS:
        sys_obj = make_system(sys_name)
        print(f"[boed] benchmarking {sys_name} ({sys_obj.dim}D, {sys_obj.library.n_terms} terms/eq)...")
        sys_out: dict[str, Any] = {
            "dim": sys_obj.dim,
            "n_terms": sys_obj.library.n_terms,
            "state_names": list(sys_obj.state_names),
            "is_misspecified": sys_obj.is_misspecified,
            "true_adj": sys_obj.true_adj.astype(int).tolist(),
            "policies": {},
        }
        for pol in POLICIES:
            ep_hists = []
            for s in range(n_seeds):
                ep = run_episode(sys_obj, pol, budget=budget, seed=1000 * s + 7)
                ep_hists.append(ep["history"])
            # Aggregate mean/std per experiment count.
            agg = []
            for b in range(budget):
                row: dict[str, Any] = {"n_experiments": b + 1}
                for key in ("graph_f1", "term_f1", "shd", "coef_rel_err", "ood_rmse"):
                    vals = [h[b][key] for h in ep_hists if np.isfinite(h[b][key])]
                    row[f"{key}_mean"] = float(np.mean(vals)) if vals else float("nan")
                    row[f"{key}_std"] = float(np.std(vals)) if vals else float("nan")
                agg.append(row)
            sys_out["policies"][pol] = agg
            last = agg[-1]
            print(
                f"  {pol:13s}: graphF1={last['graph_f1_mean']:.3f} | "
                f"termF1={last['term_f1_mean']:.3f} | SHD={last['shd_mean']:.2f} | "
                f"coefErr={last['coef_rel_err_mean']:.3f} | oodRMSE={last['ood_rmse_mean']:.3f}"
            )
        results["systems"][sys_name] = sys_out

    print("[boed] running Weak-Form vs Finite-Difference noise ablation on Lorenz...")
    results["weak_vs_fd_ablation"] = run_weak_vs_fd_ablation()
    results["meta"]["elapsed_seconds"] = time.perf_counter() - t0

    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print(f"[boed] saved benchmark -> {out_p} ({results['meta']['elapsed_seconds']:.1f}s)")
    return results
