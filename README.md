# trainable-computation-molecular-networks

Code and data to reproduce all simulations and figures, in the main text and the Supplementary Information, of:

> Trifonova, K., Falk, M. J., Rouches, M., Vaikuntanathan, S., Elowitz, M. B., & Murugan, A. Trainable computation in molecular networks.

---

## Installation

```bash
git clone https://github.com/k-trifonova/trainable-computation-molecular-networks.git
cd trainable-computation-molecular-networks
pip install -r requirements.txt
```

**Note on `eqtk`:** The chemical equilibrium solver [`eqtk`](https://eqtk.github.io) computes all equilibrium concentrations. It is listed in `requirements.txt` and installed by the command above.

The figures use the font Helvetica Neue. If it is not installed, matplotlib falls back to its default font; the results are unchanged.

---

## Repository structure

```
trainable-computation-molecular-networks/
├── src/                            # Core library modules
│   ├── training_functions.py       # Network construction, equilibrium responses, training loops
│   ├── dimer_network_utilities.py  # Network utilities and network-diagram plotting
│   └── plotting.py                 # Figure saving, loss, saving and loading of training runs
├── notebooks/                      # Jupyter notebooks (one per figure)
├── data/
│   ├── parameters/                 # Input parameters of each example
│   └── results/                    # Saved training runs and simulation results
├── figures/                        # Every plot produced by the notebooks (PNG and PDF)
│   ├── figure2/ … figure6/
│   ├── figureS1/ … figureS5/
│   └── networks/
└── requirements.txt
```

### Data

`data/parameters/` contains the inputs of each example: binding constants, initial total concentrations and training data.

`data/results/` contains the output of every training run and long simulation. The notebooks load these files by default, so every figure can be remade in minutes without retraining.

---

## Reproducing figures

Run each notebook from the `notebooks/` folder, top to bottom. Plots are saved to `figures/figureN/` as PNG (300 dpi) and PDF (editable text). The notebooks are committed with their outputs, so they can also be read without running them.

| Notebook | Figure(s) | Run time* |
|----------|-----------|-----------|
| `notebooks/01_figure2_pavlovian.ipynb` | Fig. 2b — Pavlovian conditioning | 20 s |
| `notebooks/02_figure3_supervised.ipynb` | Fig. 3 — Supervised learning (step-down to step-up, non-monotonic and 2D responses, Iris classification) | 40 s |
| `notebooks/03_figure4_generative.ipynb` | Fig. 4c — Generative training of a toggle switch | 1 min |
| `notebooks/04_figure4_phase_portrait.ipynb` | Fig. 4a — Phase portraits of the toggle switch | 10 s |
| `notebooks/05_figure5_modelfree.ipynb` | Fig. 5 — Training is model-free | 25 s |
| `notebooks/06_figure6_robust.ipynb` | Fig. 6 — Training is robust to implementation details | 50 s |
| `notebooks/07_figureS1_end_to_end.ipynb` | Fig. S1 — End-to-end kinetic model | 20 s |
| `notebooks/08_figureS2_timescale_separation.ipynb` | Fig. S2 — Timescale requirements | 30 s |
| `notebooks/09_figureS3_robustness.ipynb` | Fig. S3 — Robustness to perturbations of hidden-species levels | 20 s |
| `notebooks/10_figureS4_learning_speed.ipynb` | Fig. S4 — Learning speed | 1 min |
| `notebooks/11_figureS5_evolution_vs_learning.ipynb` | Fig. S5 — Evolution versus learning | 2 min |
| `notebooks/networks.ipynb` | Network diagrams used in Figs. 2, 3, 5 and 6 | 20 s |

\*Using the saved results, on a laptop.

### Rerunning the simulations

Each notebook has switches at the top to recompute its training runs instead of loading them:

| Notebook | Switch | Time to recompute |
|----------|--------|-------------------|
| 01, 02, 05, 06 | `RETRAIN = True` | seconds to minutes (Fig. 5a ~8 min, Fig. 6a(ii) ~5 min) |
| 03 | `RETRAIN = True` | 1.5–2 h |
| 07 | `RETRAIN = True` | 15–20 min |
| 08 | `RETRAIN = True` | ~25 min (parallel) |
| 09 | `RERUN_B`, `RERUN_C` | tens of minutes to hours (parallel) |
| 10 | `RECOMPUTE_HEATMAP = True` | ~2 min |
| 11 | `RERUN_TRAINING = True` | ~25 min |

Retraining reproduces the saved runs. In the two longest runs, Fig. 5a (70,000 epochs) and Fig. 6a(ii) (50,000 epochs), rounding differences accumulate to ~1e-8 in the trained totals and ~0.2% in the plotted output, respectively. Fig. 4 uses stochastic simulations, so rerunning notebook 03 gives statistically equivalent histograms.

---

## Citation

Trifonova, K., Falk, M. J., Rouches, M., Vaikuntanathan, S., Elowitz, M. B., & Murugan, A. Trainable computation in molecular networks.

## License

MIT (see `LICENSE`).
