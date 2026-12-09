# Collective Hysteresis and Multistability in Threshold Networks

Code, symbolic verification and numerical outputs for the paper
*Collective Hysteresis and Multistability in Threshold Networks* by Moses Boudourides
(submitted to the Journal of Complex Networks).

## Layout

```
computations/
  scripts/      model, utilities and one script per figure or check
  notebooks/    cusp_asymptotics.ipynb: symbolic verification of Theorem 5.1
  outputs/      CSV tables and logs written by the scripts
  run_all.py    runs the complete pipeline
manuscript/
  figures/      figures written by the scripts
```

## Running

```bash
pip install -r computations/requirements.txt   # Graphviz must be installed for pygraphviz
python3 computations/run_all.py
python3 computations/notebooks/build_notebook.py   # rebuilds and executes the notebook
```

All computations are deterministic (fixed seeds where random initial conditions or random
graphs are used). The full pipeline takes roughly one hour on a laptop; most of the time is
spent in the multistart census (`13_multistart_counts.py`).

## Scripts

The symbolic verification of Theorem 5.1, including the coefficient of equation (34), is the
notebook `computations/notebooks/cusp_asymptotics.ipynb`; it is the reference for those expansions.


| Script | Purpose | Figure / table |
|---|---|---|
| `01_scalar_baseline.py` | Kaye's scalar cusp and branches | Fig. 2 |
| `02_two_community.py` | Two-block branches, fold set and cusp at beta = 4 | Figs. 3, 7; Table 1 |
| `03_cusp_scaling.py` | Continuation of the heterogeneous cusp; scaling laws | Fig. 8 |
| `04_multicommunity.py` | Continuation of product states for m = 2, 3, 4 | Fig. 4 |
| `05_cusp_genericity.py` | Lyapunov–Schmidt cusp check | Table 1, App. B |
| `06_equitable_reduction.py` | Full network vs quotient trajectories | Fig. 1 |
| `08_weak_coupling_check.py` | First-order displacement of product branches | Prop. 4.5 |
| `10_nearly_decomposable.py` | Stochastic block model and karate club; box criterion | Fig. 5 |
| `11_hysteresis.py` | Quasi-static stimulus sweeps with block offsets | Fig. 6 |
| `12_asymmetric_cusps.py` | Cusps under asymmetric two-block coupling | Fig. 9 |
| `13_multistart_counts.py` | Multistart census of stable quotient equilibria | Fig. 4 |
| `14_stability_criteria.py` | Exact vs sufficient full-network stability criteria | Sec. 4.3 |
| `15_sweep_robustness.py` | Sweep residuals and step-size halving (`outputs/sweep_robustness.csv`) | Sec. 4.4, App. C |
| `16_plateau_states.py` | Block activities and stability on hysteresis plateaus (`outputs/plateau_states.csv`) | Sec. 4.4 |
| `17_cusp_acceptance.py` | Off-diagonal diagnostics of the continued cusps (Gamma law only) | App. C |
| `18_cusp_highprecision.py` | 60-digit recomputation of the continued cusps | Fig. 8, App. C |

`model.py` holds the threshold distributions and quotient utilities, `box.py` the explicit
coupling threshold eta*(u, beta) of Corollary 4.8, and `networks.py` the network constructions and
full-network solvers. Zachary's karate club is loaded from NetworkX; the realized block-model network is saved in
`computations/outputs/sbm_adjacency.csv` and `sbm_blocks.csv`.
