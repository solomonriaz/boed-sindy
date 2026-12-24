# boed-sindy

**Works out the equations behind a system by choosing which experiment to run next.**

Watching a system run often isn't enough to tell which parts drive which. This project picks the experiment where the possible explanations disagree most, runs it, and updates its guess. On a simulated 5-gene circuit it gets 0.20 connections wrong on average. Watching passively gets 11.00 wrong, and random experiments get 2.40 wrong.

Under the hood: weak-form SINDy, sparse Bayesian learning and expected information gain.

![CI](https://github.com/solomonriaz/boed-sindy/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)

<p align="center">
  <img src="assets/discovery_demo.gif" alt="5-node nonlinear gene regulatory circuit discovered step by step under BOED-EIG interventions" width="660">
</p>

---

## Key Findings

1. **Passive observation collapses on sparse feedback networks.** Across 5 seeds on the 5-node nonlinear gene circuit (105 candidate degree-2 library terms), repeating the unperturbed trajectory 8 times yields **`term F1 = 0.204`**, **`SHD = 11.00`**, and **`coef error = 4.457`** (`OOD RMSE = 3.307`).
2. **`BOED-EIG` achieves exact or near-exact discovery across every well-specified system.** With 8 total experiments (1 baseline + 7 active perturbations):
   - **5-node gene circuit:** **`graph F1 = 0.994`**, **`term F1 = 0.970`**, **`SHD = 0.20`** (**55× lower** than passive, **12× lower** than random `2.40`, **7× lower** than D-optimal and max-variance `1.40`), **`OOD RMSE = 0.007`**.
   - **Chaotic Lorenz attractor:** **`graph F1 = 1.000`**, **`term F1 = 1.000`**, **`SHD = 0.00`**, **`coef error = 0.004`** (the only policy hitting `1.000` term F1 across all 5 seeds; passive = `0.700`, random = `0.921`).
   - **3-species Lotka–Volterra food web:** **`graph F1 = 1.000`**, **`term F1 = 1.000`**, **`SHD = 0.00`**, **`coef error = 0.004`** (passive = `0.567` term F1, `1.097` coef error).
3. **Weak-form integration by parts slashes noise error 2–21×.** Replacing noisy finite-difference derivatives with $O(h^4)$ Simpson weak-form integration against $C^1$ bump functions $\phi(\tau)=\sin^2(\pi\tau)$ reduces Lorenz coefficient error from `0.021 → 0.001` at $\sigma=0.005$ (`F1: 0.713 → 1.000`), `0.026 → 0.007` at $\sigma=0.02$, and `0.221 → 0.090` at $\sigma=0.10$.
4. **Honest misspecification test (Hill-kinetics repressilator).** When the true ODE contains rational Hill functions outside the degree-3 polynomial library, *no* method reaches `SHD = 0.00`. `max_variance` slightly edges `BOED-EIG` on graph F1 (`0.938` vs. `0.925`), while both cut OOD rollout RMSE **~10×** over random (`0.765 → 0.078 / 0.079`) and **~36×** over passive (`2.867 → 0.079`).

---

## Visual Results

### Sample Efficiency Across 4 Dynamical Systems (5 Seeds, Budget = 8)
<p align="center">
  <img src="assets/sample_efficiency.png" alt="Graph F1 vs intervention budget across 4 ODE systems" width="98%">
</p>

### Parameter Recovery Error (Well-Specified Systems)
<p align="center">
  <img src="assets/coefficient_error.png" alt="Relative coefficient error vs experiment budget" width="98%">
</p>

### Weak-Form Integral SINDy vs. Finite-Difference SINDy Under Noise
<p align="center">
  <img src="assets/weak_vs_fd.png" alt="Lorenz noise ablation comparing Weak-Form ARD-SINDy vs FD-ARD and Weak-Form STLSQ" width="95%">
</p>

---

## Method

1. **Weak-Form ODE System** — For each state trajectory with smooth $C^\infty$ gated forcing $u(t)$, integrate against $\phi(\tau)=\sin^2(\pi\tau)$ over sliding windows using $O(h^4)$ Simpson quadrature so boundary terms vanish identically and derivatives fall on analytic $\dot\phi$:
   $$-\int \dot\phi(t) x_i(t)\,dt - \int \phi(t) u_i(t)\,dt = \sum_{j=1}^P \xi_{ji} \int \phi(t)\,\theta_j(\mathbf{x}(t))\,dt.$$
2. **Closed-Form Bayesian ARD Posterior** — MacKay Empirical Bayes / Relevance Vector Machine estimates both the sparse mean $\hat\Xi$ and per-equation posterior covariance $\Sigma_i$ without hand-tuning an STLSQ threshold.
3. **BOED-EIG Acquisition** — Samples candidate ODEs $\{\Xi^{(m)}\}_{m=1}^M$ from the ARD posterior, simulates each candidate intervention (IC kick, smooth pulse, or multiplicative knockdown), and ranks interventions using the dual-matrix Gaussian mutual information plus a full-library structural exploration term:
   $$\text{EIG}(u) = \frac{1}{2}\log\det\!\left(I + \frac{1}{M\tilde\sigma^2} Y_c Y_c^\top\right) + \frac{1}{4}\log\det\!\left(I + \frac{1}{W}\Phi_u^\top \Phi_u\right).$$

---

## Verified Benchmark Summary ([`results/benchmark.json`](results/benchmark.json))

Metrics at total budget `N = 8` (1 baseline + 7 selected experiments), mean across 5 seeds:

| System | Policy | Graph F1 ↑ | Term F1 ↑ | SHD ↓ | Coef Rel Err ↓ | OOD Rollout RMSE ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `lotka_volterra_3` | `passive` | 0.918 | 0.567 | 1.20 | 1.097 | 1.316 |
| `lotka_volterra_3` | `random` | **1.000** | **1.000** | **0.00** | 0.006 | **0.012** |
| `lotka_volterra_3` | `d_optimal` | **1.000** | **1.000** | **0.00** | 0.007 | 0.019 |
| `lotka_volterra_3` | `max_variance` | **1.000** | **1.000** | **0.00** | 0.005 | **0.012** |
| `lotka_volterra_3` | **`boed_eig`** | **1.000** | **1.000** | **0.00** | **0.004** | **0.012** |
| `lorenz` | `passive` | 0.988 | 0.700 | 0.20 | 0.106 | 0.175 |
| `lorenz` | `random` | 0.988 | 0.921 | 0.20 | 0.022 | 0.043 |
| `lorenz` | `d_optimal` | **1.000** | 0.987 | **0.00** | 0.005 | **0.013** |
| `lorenz` | `max_variance` | **1.000** | 0.973 | **0.00** | **0.004** | 0.015 |
| `lorenz` | **`boed_eig`** | **1.000** | **1.000** | **0.00** | **0.004** | 0.020 |
| `gene_circuit_5` | `passive` | 0.629 | 0.204 | 11.00 | 4.457 | 3.307 |
| `gene_circuit_5` | `random` | 0.921 | 0.881 | 2.40 | 0.408 | 0.031 |
| `gene_circuit_5` | `d_optimal` | 0.955 | 0.922 | 1.40 | 0.242 | 0.023 |
| `gene_circuit_5` | `max_variance` | 0.952 | 0.957 | 1.40 | 0.107 | 0.014 |
| `gene_circuit_5` | **`boed_eig`** | **0.994** | **0.970** | **0.20** | **0.098** | **0.007** |
| `repressilator_misspec` | `passive` | 0.783 | — | 3.20 | — | 2.867 |
| `repressilator_misspec` | `random` | 0.859 | — | 2.00 | — | 0.765 |
| `repressilator_misspec` | `d_optimal` | 0.910 | — | 1.20 | — | 0.441 |
| `repressilator_misspec` | **`max_variance`** | **0.938** | — | **0.80** | — | **0.078** |
| `repressilator_misspec` | `boed_eig` | 0.925 | — | 1.00 | — | 0.079 |

## Limitations

- **Library misspecification caps exact discovery.** On `repressilator_misspec`, polynomial approximations capture local trajectories accurately (`OOD RMSE = 0.079`) yet still add spurious degree-3 cross-edges (`SHD = 0.80–1.00`).
- **Simple 3-species systems saturate quickly.** On `lotka_volterra_3`, all active policies reach `term F1 = 1.000` within 3–4 experiments; the advantage of `BOED-EIG` over simpler heuristics widens sharply as dimensionality and sparsity grow (`gene_circuit_5`, 105 terms).
- **Lotka–Volterra OOD rollout note.** `OOD RMSE` averages two of the three held-out perturbations there. The third pushes a population below zero, and the real system itself blows up, so no model can be scored on it.
- **Full-state observation assumed.** Hidden/latent species (partial observability) and non-Gaussian observation noise are not modeled.

## Quickstart

```bash
git clone https://github.com/solomonriaz/boed-sindy.git
cd boed-sindy
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

pytest -v
ruff check src tests
boed-sindy benchmark --seeds 5 --budget 8 --out-json results/benchmark.json
boed-sindy plot --report-json results/benchmark.json --assets-dir assets
```

## References

- S. L. Brunton, J. L. Proctor, and J. N. Kutz, *"Discovering governing equations from data by sparse identification of nonlinear dynamical systems"*, PNAS 2016.
- D. A. Messenger and D. M. Bortz, *"Weak SINDy: Galerkin-based data-driven model selection"*, SIAM Multiscale Model. Simul. 2021.
- M. E. Tipping, *"Sparse Bayesian Learning and the Relevance Vector Machine"*, JMLR 2001.
- N. Houlsby et al., *"Bayesian Active Learning for Classification and Preference Learning"*, 2011.

## License

MIT — see [LICENSE](LICENSE).
