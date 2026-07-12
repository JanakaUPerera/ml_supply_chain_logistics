# Supply Chain Network Optimization — GA vs. MIP

> Re-optimizing plant-to-order assignment in a real multi-plant distribution network to minimize total shipping + handling cost, subject to production and capacity constraints. Solved two ways — a from-scratch Genetic Algorithm and an exact Mixed-Integer Program — and compared head to head on solution quality, runtime, and scalability.

**Academic context:** NIB 7072 Machine Learning — MSc Data Science, Coventry University / NIBM Sri Lanka (2025)
**Portfolio context:** Designed as a Data Engineer portfolio project demonstrating combinatorial optimization, operations-research modelling, and rigorous experimental comparison of a metaheuristic against an exact solver.

**Status:** Planning complete — implementation not yet started. See `WORK_PLAN.md` (local) for the phase breakdown and `STUDY_GUIDE.md` for finished-phase write-ups as they land.

---

## Problem Statement

A manufacturer ships products from a network of plants to a single distribution hub. Each historical order was assigned to one plant, but that assignment wasn't necessarily the cheapest feasible option — plants differ in per-unit handling cost, and freight cost depends on which port the shipping plant uses, the carrier, and the shipment's weight band. Plants can only ship products they actually produce, and each plant has a finite daily capacity.

**The task:** re-assign every order to a plant that minimizes total cost (freight + handling) while respecting production compatibility and capacity limits — then solve that assignment problem two different ways and compare them.

| Property | Value |
|---|---|
| Dataset | Supply Chain Logistics Problem (real distribution-network case study) |
| Order records | 9,215 (single-day snapshot) |
| Plants / warehouses | 19 |
| Distinct products | 772 |
| Destination hub | 1 (all orders converge on one port) |
| Freight rate lanes | 1,540 (carrier × origin port × weight band) |
| Orders with a genuine multi-plant choice | ~2,927 (the rest have only one feasible plant) |
| Problem class | Capacitated Generalized Assignment Problem (NP-hard) |

---

## Approach

| Method | Role |
|---|---|
| **Genetic Algorithm** (built from scratch — chromosome, selection, crossover, mutation, elitism) | Scalable metaheuristic; degrades gracefully as problem size grows |
| **Mixed-Integer Program** (PuLP + CBC) | Exact optimum on smaller/medium instances; ground truth for GA quality |

Both are run across increasing problem sizes (from a handful of orders up to the full flexible-order set) to characterize where each method's runtime and solution quality diverge — the central comparative question of this project.

---

## Project Structure

```
ml_supply_chain_logistics/
│
├── notebooks/
│   ├── 01_problem_definition_literature_review.ipynb   # Formulation, literature review, GA/MIP motivation
│   ├── 02_data_preparation_analysis.ipynb               # Cost/demand/capacity/feasibility matrices, assumptions
│   ├── 03_genetic_algorithm.ipynb                       # GA design, tuning, convergence analysis
│   ├── 04_mip_formulation.ipynb                         # PuLP/CBC model, exact solutions
│   └── 05_comparative_analysis.ipynb                    # GA vs MIP: quality, time, scalability, reflection
│
├── src/
│   └── optimization/
│       ├── data_prep.py       # Build cost/capacity/feasibility matrices from the raw workbook
│       ├── ga_solver.py       # Genetic Algorithm engine
│       ├── mip_solver.py      # PuLP MIP model
│       └── evaluation.py      # Shared comparison metrics and plots
│
├── docs/                       # Literature review notes (local only)
├── outputs/
│   ├── figures/                # Convergence plots, cost comparisons (regenerable)
│   └── results/                # Best solutions + comparison tables (small, kept in git)
│
├── tests/
├── dataset/                     # Source workbook (gitignored)
├── requirements.txt
├── STUDY_GUIDE.md               # Concept + reasoning write-up, updated after each phase
└── README.md
```

---

## Task Coverage

| Task | Weight | Status |
|---|---|---|
| 1. Problem Definition & Literature Review | 15% | Not started |
| 2. Data Preparation & Problem Analysis | 10% | Not started |
| 3. Genetic Algorithm Design & Implementation | 30% | Not started |
| 4. Mixed-Integer Programming Formulation | 25% | Not started |
| 5. Comparative Analysis & Critical Reflection | 20% | Not started |

---

## Tech Stack

| Layer | Technologies |
|---|---|
| Data processing | Python 3.13, Pandas, NumPy, openpyxl |
| Genetic Algorithm | NumPy (hand-built — chromosome, selection, crossover, mutation, elitism) |
| Exact optimization | PuLP with the CBC solver (open-source, no license required) |
| Hyperparameter search | Grid/random search over population size, crossover/mutation rates, generations |
| Visualisation | Matplotlib, Seaborn |

---

## Setup

```bash
# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux

# Install dependencies
pip install -r requirements.txt

# Source data already sits in dataset/Supply chain logistics problem.xlsx

# Run notebooks in order
jupyter notebook notebooks/
```

---

*MSc Data Science — Coventry University / NIBM Sri Lanka, 2025*
