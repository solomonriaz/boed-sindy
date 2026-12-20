"""Dark-slate publication figures and animated causal discovery GIF for boed-sindy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from boed_sindy.benchmark import run_episode
from boed_sindy.sindy import adjacency_from_xi
from boed_sindy.systems import ALL_SYSTEMS, make_system

BG = "#0d1117"
PANEL = "#161b22"
GRID_C = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
CYAN = "#58a6ff"
TEAL = "#3fb950"
AMBER = "#f0883e"
CORAL = "#f778ba"
PURPLE = "#bc8cff"

POL_STYLE = {
    "passive": ("Passive (no intervention)", MUTED, "s", "--"),
    "random": ("Random perturbation", AMBER, "^", "-"),
    "d_optimal": ("D-optimal (Fisher log-det)", PURPLE, "v", "-"),
    "max_variance": ("Max variance (disagreement)", CYAN, "o", "-"),
    "boed_eig": ("BOED-EIG (ours)", TEAL, "D", "-"),
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": GRID_C,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": TEXT,
            "grid.color": GRID_C,
            "grid.alpha": 0.45,
            "legend.facecolor": PANEL,
            "legend.edgecolor": GRID_C,
            "font.size": 10,
            "savefig.facecolor": BG,
            "savefig.dpi": 160,
        }
    )


def plot_sample_efficiency(report: dict[str, Any], out_path: str | Path) -> None:
    """2x2 panel: Graph F1 vs experiment budget across all 4 ODE systems."""
    _apply_style()
    titles = {
        "lotka_volterra_3": "3-Species Food Web (Lotka-Volterra)",
        "lorenz": "Chaotic Lorenz Attractor",
        "gene_circuit_5": "5-Node Sparse Gene Network (105 terms)",
        "repressilator_misspec": "Repressilator (Hill Kinetics — Misspecified!)",
    }
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6))
    for ax, sys_name in zip(axes.ravel(), ALL_SYSTEMS, strict=True):
        sdata = report["systems"][sys_name]
        for pol, (lbl, col, mk, ls) in POL_STYLE.items():
            rows = sdata["policies"][pol]
            xs = [r["n_experiments"] for r in rows]
            ys = np.array([r["graph_f1_mean"] for r in rows])
            sd = np.array([r["graph_f1_std"] for r in rows])
            ax.plot(xs, ys, label=lbl, color=col, marker=mk, ls=ls, lw=2.2, markersize=5.5)
            ax.fill_between(xs, np.clip(ys - 0.5 * sd, 0, 1), np.clip(ys + 0.5 * sd, 0, 1), color=col, alpha=0.10)
        ax.set_title(titles[sys_name], fontweight="bold", fontsize=11)
        ax.set_xlabel("Total Experiments (1 baseline + interventions)")
        ax.set_ylabel("Directed Causal Graph F1")
        ax.set_ylim(0.2, 1.04)
        ax.set_xticks(range(1, report["meta"]["budget"] + 1))
        ax.grid(True, alpha=0.35)
        ax.legend(fontsize=7.8, loc="lower right")
    fig.suptitle(
        "Active Causal Discovery: Graph F1 vs. Intervention Budget (Mean +/- 0.5 SD, 5 Seeds)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_term_and_ood(report: dict[str, Any], out_path: str | Path) -> None:
    """Exact coefficient error and OOD rollout RMSE for well-specified systems."""
    _apply_style()
    spec_systems = ["lotka_volterra_3", "lorenz", "gene_circuit_5"]
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.6))
    for ax, sys_name in zip(axes, spec_systems, strict=True):
        sdata = report["systems"][sys_name]
        for pol, (lbl, col, mk, ls) in POL_STYLE.items():
            rows = sdata["policies"][pol]
            xs = [r["n_experiments"] for r in rows]
            ys = [max(r["coef_rel_err_mean"], 1e-3) for r in rows]
            ax.semilogy(xs, ys, label=lbl, color=col, marker=mk, ls=ls, lw=2.1, markersize=5)
        ax.set_title(sys_name.replace("_", " ").title(), fontweight="bold")
        ax.set_xlabel("Total Experiments")
        ax.set_ylabel("Relative Coefficient Error (log)")
        ax.set_xticks(range(1, report["meta"]["budget"] + 1))
        ax.grid(True, alpha=0.35)
        if ax is axes[0]:
            ax.legend(fontsize=7.6, loc="upper right")
    fig.suptitle(
        "Parameter Recovery Error: Passive Observation vs. Active Interventions",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_weak_vs_fd(report: dict[str, Any], out_path: str | Path) -> None:
    """Noise robustness ablation: Weak-Form ARD-SINDy vs Finite-Diff ARD vs Weak-Form STLSQ."""
    _apply_style()
    ab = report["weak_vs_fd_ablation"]
    noises = sorted(ab.keys(), key=float)
    xs = [float(n) for n in noises]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    styles = [
        ("fd_ard", "Finite-Diff + ARD-SINDy", CORAL, "s", "--"),
        ("weak_stlsq", "Weak-Form + STLSQ", AMBER, "^", "-"),
        ("weak_ard", "Weak-Form + ARD-SINDy (ours)", TEAL, "D", "-"),
    ]
    for key, lbl, col, mk, ls in styles:
        f1s = [ab[n][key]["term_f1"] for n in noises]
        errs = [max(ab[n][key]["coef_rel_err"], 1e-3) for n in noises]
        axes[0].plot(xs, f1s, label=lbl, color=col, marker=mk, ls=ls, lw=2.3, markersize=6)
        axes[1].semilogy(xs, errs, label=lbl, color=col, marker=mk, ls=ls, lw=2.3, markersize=6)
    axes[0].set_title("Lorenz Term Support F1 vs. Noise", fontweight="bold")
    axes[0].set_xlabel("Gaussian Measurement Noise Std")
    axes[0].set_ylabel("Term F1 (higher is better)")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(True, alpha=0.35)
    axes[0].legend(fontsize=8.5)
    axes[1].set_title("Lorenz Coefficient Error vs. Noise", fontweight="bold")
    axes[1].set_xlabel("Gaussian Measurement Noise Std")
    axes[1].set_ylabel("Relative Coefficient Error (log)")
    axes[1].grid(True, alpha=0.35)
    axes[1].legend(fontsize=8.5)
    fig.suptitle(
        "Why Weak-Form Integration by Parts Beats Finite-Difference Derivatives Under Noise",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_discovery_gif(out_path: str | Path) -> None:
    """Animated GIF: 5-node gene regulatory causal graph snapping into focus under BOED-EIG."""
    _apply_style()
    sys_g = make_system("gene_circuit_5")
    n = sys_g.dim
    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, n, endpoint=False)
    pos = np.stack([np.cos(angles), np.sin(angles)], axis=1)

    frames = []
    # Reconstruct step-by-step adjacency from true support? Run episode snapshot via recording final_xi;
    # Here run progressive budgets 1..8 cleanly for exact step frames!
    for step_b in range(1, 9):
        sub_ep = run_episode(sys_g, "boed_eig", budget=step_b, seed=7)
        xi_hat = np.array(sub_ep["final_xi"], dtype=np.float64)
        adj_hat = adjacency_from_xi(xi_hat, sys_g.library, tol=0.05)
        h_last = sub_ep["history"][-1]

        fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.1))
        for ax, adj, title, is_pred in [
            (axes[0], sys_g.true_adj, "Ground-Truth Causal Graph", False),
            (axes[1], adj_hat, f"Discovered (Exp #{step_b}: {h_last['chosen']})", True),
        ]:
            ax.set_xlim(-1.45, 1.45)
            ax.set_ylim(-1.4, 1.45)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for i in range(n):
                for j in range(n):
                    if i == j or not adj[i, j]:
                        continue
                    if is_pred:
                        col = TEAL if sys_g.true_adj[i, j] else CORAL
                    else:
                        col = CYAN
                    p_src, p_dst = pos[j], pos[i]
                    ax.annotate(
                        "",
                        xy=p_dst * 0.78 + p_src * 0.22,
                        xytext=p_src * 0.78 + p_dst * 0.22,
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=2.0, shrinkA=2, shrinkB=2, connectionstyle="arc3,rad=0.14"),
                    )
            for i in range(n):
                ax.scatter(pos[i, 0], pos[i, 1], s=680, color=PANEL, edgecolors=TEXT, linewidths=2.0, zorder=5)
                ax.text(pos[i, 0], pos[i, 1], sys_g.state_names[i], ha="center", va="center", fontweight="bold", fontsize=10, color=TEXT, zorder=6)
            ax.set_title(title, fontsize=10.2, fontweight="bold")
        fig.suptitle(
            f"boed-sindy | Graph F1={h_last['graph_f1']:.2f} | Term F1={h_last['term_f1']:.2f} | SHD={int(h_last['shd'])} (green=TP, pink=FP)",
            fontsize=10.4,
            fontweight="bold",
            y=0.97,
        )
        plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(rgba).convert("RGB"))
        plt.close(fig)

    # Hold final frame
    frames.extend([frames[-1]] * 4)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=650, loop=0, optimize=True)


def generate_all_assets(report_json: str | Path = "results/benchmark.json", assets_dir: str | Path = "assets") -> None:
    out = Path(assets_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads(Path(report_json).read_text())
    plot_sample_efficiency(report, out / "sample_efficiency.png")
    plot_term_and_ood(report, out / "coefficient_error.png")
    plot_weak_vs_fd(report, out / "weak_vs_fd.png")
    plot_discovery_gif(out / "discovery_demo.gif")
    print(f"[viz] saved all boed-sindy assets -> {out}")
