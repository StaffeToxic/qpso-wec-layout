# Quantum-behaved PSO (QPSO) for Wave Energy Converter (WEC) Layout Optimization

[![Tests](https://github.com/StaffeToxic/qpso-wec-layout/actions/workflows/tests.yml/badge.svg)](https://github.com/StaffeToxic/qpso-wec-layout/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Can an optimizer really improve a wave farm, or is it exploiting its own surrogate model?** This project moves 49 wave energy converters with Quantum-behaved PSO and only trusts gains that two independent models agree on.

![Gain by starting layout quality. The single-model gain stays near 5% even for the best layout, while the consensus gain falls to about zero.](results/fronteira_credibilidade.png)

Predicted power gain on the Sydney 49-buoy dataset, by quality of the starting layout:

| Starting layout | MLP optimized alone | Random Forest cross-check | Consensus optimization |
|---|---:|---:|---:|
| 10th percentile | +9.90% | +4.39% | **+5.36%** |
| Median | +7.96% | +1.78% | **+2.71%** |
| 90th percentile | +5.88% | −0.23% | **+0.87%** |
| Best in dataset | +4.85% | −1.20% | **+0.10%** |

A single model promises almost 5% over the best known layout, and the second model rejects it. Poor layouts can be improved; no credible gain was found over the best one. These are surrogate predictions, not hydrodynamic simulations. The [theory notes](docs/teoria_qpso_continuo_layout.md) (Portuguese) give the method and the full analysis.

---

## Overview

This repository provides an implementation of **Quantum-behaved Particle Swarm Optimization (QPSO)** combined with **machine learning surrogate models** to solve the high-dimensional layout optimization problem for **Wave Energy Converter (WEC)** farms.

### What is QPSO?
Quantum-behaved Particle Swarm Optimization (QPSO) is a physics-inspired metaheuristic grounded in quantum mechanics and the Heisenberg uncertainty principle. In classical PSO, particles navigate search spaces via velocity and Newtonian kinematics. In contrast, QPSO assumes particles exist in a quantum state within a delta potential well:
- Particle positions are sampled from a double exponential probability distribution centered around a local stochastic attractor.
- The absence of velocity vectors reduces hyperparameter tuning (governed primarily by a contraction-expansion coefficient $\alpha$).
- Simulated quantum tunneling enables particles to overcome high-energy barrier regions, preventing premature convergence to suboptimal local extrema.

### The WEC Layout Problem
Optimizing the placement of wave energy converters (e.g., 49 or 100 submerged buoys within a designated offshore lease area) is critical for maximizing total energy harvest. However:
- Buoys interact hydrodynamically (destructive wave interference and shadow effects reduce aggregate electrical output).
- High-fidelity computational fluid dynamics (BEM hydrodynamic simulations) require hours to days per layout evaluation.
- Surrogate modeling (Random Forest and smooth Multi-Layer Perceptron ensembles) allows rapid continuous and discrete search evaluations.
- To prevent optimization algorithms from exploiting surrogate inaccuracies ("extrapolating into unverified high-power regions"), we introduce **Consensus Optimization** ($\min(\hat{P}_\mathrm{MLP}, \hat{P}_\mathrm{RF})$) and Lower Confidence Bound (LCB) trust regions, so that a layout scores high only when both models agree.

---

## Repository Structure

```text
qpso-wec-layout/
├── src/                          # Optimizers, surrogates and runnable experiments
│   ├── qpso_continuo.py          # Continuous QPSO core (LCB trust region, boundary clamping, distance repair)
│   ├── qpso_discreto.py          # Discrete QPSO core for buoy selection via SHAP-additive surrogate fitness
│   ├── surrogate.py              # Smooth MLP ensemble and Random Forest surrogates
│   ├── bench_funcs.py            # Analytical benchmark surfaces that need no dataset
│   ├── experimento_consenso.py   # Consensus optimization (min(MLP, RF)) against surrogate extrapolation
│   ├── experimento_mover.py      # Continuous repositioning of suboptimal layouts
│   ├── experimentos.py           # Multi-seed ablation and distance-constraint experiments
│   └── paths.py                  # Dataset and output locations
├── tests/                        # pytest suite (23 tests, no dataset required)
├── docs/                         # Theory notes and comparisons with published work (Portuguese)
└── results/                      # Committed figures, tables and raw JSON outputs
```

---

## Dataset Acquisition and Setup

The experiments utilize benchmark datasets from real-sea hydrodynamic evaluations for 49-buoy wave farms located in **Sydney** and **Perth**.

### Dataset Reference
The dataset was produced from the wave farm layout benchmark introduced by:
> Neshat, M., Alexander, B., Sergiienko, N. Y., & Wagner, M. (2020). *Optimisation of Large Wave Farms using a Multi-strategy Evolutionary Framework*. In *Proceedings of the 2020 Genetic and Evolutionary Computation Conference (GECCO '20)*, pp. 1150–1158. DOI: [10.1145/3377930.3390235](https://doi.org/10.1145/3377930.3390235).

The data is available as [Large-scale Wave Energy Farm](https://archive.ics.uci.edu/dataset/882/large+scale+wave+energy+farm) in the UCI Machine Learning Repository.

### Expected Placement and Format
Scripts query SQLite database files in the repository root directory with a table named `wec_data`:
- `WEC_Sydney_49.db`
- `WEC_Perth_49.db`

If you have acquired the raw CSV files (`WEC_Sydney_49.csv` and `WEC_Perth_49.csv`), place them in the repository root and convert them into SQLite format with this one-liner:

```python
import sqlite3
import pandas as pd

for site in ["Sydney", "Perth"]:
    csv_file = f"WEC_{site}_49.csv"
    db_file = f"WEC_{site}_49.db"
    df = pd.read_csv(csv_file)
    with sqlite3.connect(db_file) as conn:
        df.to_sql("wec_data", conn, if_exists="replace", index=False)
    print(f"Created {db_file} successfully.")
```

---

## Quickstart

### 1. Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/StaffeToxic/qpso-wec-layout.git
cd qpso-wec-layout
pip install -r requirements.txt
```

### 2. Run Test Suite
The full test suite validates continuous and discrete QPSO mechanics, surrogate bounds, and convergence behavior using synthetic and analytic surfaces (no dataset required):
```bash
python -m pytest -v
```

### 3. Run Consensus Optimization
With dataset files in place, execute consensus optimization to test credible buoy repositioning:
```bash
python src/experimento_consenso.py
```

### 4. Validate Surrogates
Evaluate surrogate fitting ($R^2$ and MAE) across train/test splits:
```bash
python src/surrogate_validation.py
```

---

## More Results

### Multi-Algorithm Convergence Across Sites
Comparison of hybrid evolutionary and quantum-inspired methods:

![Cross-Dataset Convergence](results/resultado_imgs/cross_dataset.png)

### Optimized Buoy Positioning
Example of spatial configuration of 49 WEC buoys under hydrodynamic and spatial boundary constraints:

![WEC Sydney Layout](results/resultado_imgs/wec_sydney_49_db_boias.png)

---

## Contributing

Bug reports and new experiments are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

If you use this software, please cite it using the metadata in [CITATION.cff](CITATION.cff)
(GitHub's "Cite this repository" button exports it as APA or BibTeX).

## License

Copyright (c) 2026 Anthony Oliveira. Released under the [MIT License](LICENSE).
