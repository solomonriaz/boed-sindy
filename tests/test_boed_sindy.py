"""Tests for boed-sindy: weak-form exactness, ARD recovery, BOED policy sanity, and misspecification."""

from __future__ import annotations

import numpy as np
import pytest

from boed_sindy.benchmark import _eval_ood_rollout_rmse, run_episode
from boed_sindy.sindy import Trajectory, build_weak_form_system, evaluate_discovery, fit_ard_sindy
from boed_sindy.systems import make_system


def test_weak_form_exact_on_noiseless_lorenz() -> None:
    sys_l = make_system("lorenz")
    cands = sys_l.candidate_interventions()
    trajs = []
    for iv in [sys_l.baseline_intervention(), cands[0], cands[3], cands[6]]:
        t, x, u = sys_l.simulate(iv, rng=None, noise_std=0.0)
        trajs.append(Trajectory(t, x, u))
    phi, y = build_weak_form_system(trajs, sys_l.library)
    # Exact true Xi satisfies Phi @ true_xi == Y to integration accuracy.
    rel_res = np.linalg.norm(phi @ sys_l.true_xi - y) / np.linalg.norm(y)
    assert rel_res < 5e-3

    post = fit_ard_sindy(phi, y)
    m = evaluate_discovery(post.mean, sys_l.true_xi, sys_l.true_adj, sys_l.library)
    assert m["term_f1"] == 1.0
    assert m["coef_rel_err"] < 0.02


def test_boed_episode_recovers_lotka_volterra() -> None:
    sys_lv = make_system("lotka_volterra_3")
    ep = run_episode(sys_lv, "boed_eig", budget=6, seed=0)
    last = ep["history"][-1]
    assert last["graph_f1"] >= 0.85
    assert last["term_f1"] >= 0.80


def test_repressilator_misspecified_runs_cleanly() -> None:
    sys_r = make_system("repressilator_misspec")
    ep = run_episode(sys_r, "boed_eig", budget=4, seed=1)
    assert len(ep["history"]) == 4
    assert np.isfinite(ep["history"][-1]["graph_f1"])


@pytest.mark.parametrize("name", ["lotka_volterra_3", "lorenz", "gene_circuit_5"])
def test_true_equations_have_no_rollout_error(name: str) -> None:
    system = make_system(name)
    assert system.true_xi is not None
    assert _eval_ood_rollout_rmse(system, system.true_xi) == pytest.approx(0.0, abs=1e-9)
    assert _eval_ood_rollout_rmse(system, np.zeros_like(system.true_xi)) > 0.1
