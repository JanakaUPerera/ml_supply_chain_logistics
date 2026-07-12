"""Mixed-Integer Program (PuLP/CBC) for the plant-to-order assignment problem.

Same formulation as ga_solver's GA (see WORK_PLAN.md Section 3): binary
x[gene, allele] assignment variables, plus a per-plant surplus variable that
softens the capacity constraint. A hard capacity constraint would report
infeasible immediately — the network has a structural capacity shortfall
(total capacity across all 19 plants < total orders, confirmed in
notebooks/03_genetic_algorithm.ipynb), so some violation is mathematically
unavoidable. The surplus is penalised in the objective at the SAME weight
the GA uses (penalty_weight, default 5000), making the two methods directly
comparable in Phase 5 rather than just structurally similar.

Built on top of GAProblem (src.optimization.ga_solver) so the MIP solves
against exactly the same cost/capacity/feasibility numbers the GA used —
nothing is re-derived. Validated interactively in
notebooks/04_mip_formulation.ipynb before being consolidated here.
"""

from __future__ import annotations

import numpy as np
import pulp

from src.optimization.ga_solver import PENALTY_WEIGHT_DEFAULT, GAProblem


def build_mip(gp: GAProblem, penalty_weight: float = PENALTY_WEIGHT_DEFAULT):
    """Builds the MILP: minimize cost + penalty_weight * capacity surplus.

    Returns (prob, x, surplus) — the PuLP problem and its decision variables,
    so the caller can solve it and then decode the solution with extract_solution().
    """
    prob = pulp.LpProblem("PlantAssignment", pulp.LpMinimize)

    x = {}
    plant_vars: dict[int, list] = {p: [] for p in range(gp.n_plants)}
    for g in range(gp.n_genes):
        for a in range(gp.n_alleles[g]):
            var = pulp.LpVariable(f"x_{g}_{a}", cat="Binary")
            x[g, a] = var
            plant_vars[gp.plant_table[g, a]].append(var)

    surplus = {p: pulp.LpVariable(f"surplus_{p}", lowBound=0) for p in range(gp.n_plants)}

    cost_terms = pulp.lpSum(
        gp.cost_table[g, a] * x[g, a] for g in range(gp.n_genes) for a in range(gp.n_alleles[g])
    )
    penalty_terms = penalty_weight * pulp.lpSum(surplus.values())
    prob += cost_terms + penalty_terms

    # (1) each order assigned exactly once
    for g in range(gp.n_genes):
        prob += pulp.lpSum(x[g, a] for a in range(gp.n_alleles[g])) == 1

    # (2) capacity, softened: load - capacity <= surplus, surplus >= 0
    for p in range(gp.n_plants):
        prob += pulp.lpSum(plant_vars[p]) + int(gp.fixed_load_arr[p]) - int(gp.capacity_arr[p]) <= surplus[p]

    return prob, x, surplus


def extract_solution(gp: GAProblem, x: dict) -> np.ndarray:
    """Reads a solved MIP's x variables back into a GA-style chromosome
    (one allele index per gene), so it can be scored with ga_solver.fitness()
    for a direct, like-for-like comparison against GA results."""
    assignment = np.zeros(gp.n_genes, dtype=int)
    for g in range(gp.n_genes):
        for a in range(gp.n_alleles[g]):
            if x[g, a].value() == 1:
                assignment[g] = a
                break
    return assignment


def solve_mip(gp: GAProblem, penalty_weight: float = PENALTY_WEIGHT_DEFAULT, time_limit: int | None = None) -> dict:
    """Builds, solves, and decodes a MIP in one call."""
    prob, x, _surplus = build_mip(gp, penalty_weight)
    prob.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=time_limit))

    assignment = extract_solution(gp, x)
    return {
        "status": pulp.LpStatus[prob.status],
        "assignment": assignment,
        "objective": pulp.value(prob.objective),
    }


def synthetic_scale(gp: GAProblem, multiplier: int) -> GAProblem:
    """Tiles a real problem `multiplier` times into a larger synthetic instance,
    purely for solver scalability stress-testing — NOT a claim about real
    network size. Used to find where CBC's solve time actually starts growing
    (it stayed near-linear up to ~62K binary variables — see
    notebooks/04_mip_formulation.ipynb's stress test)."""
    big = GAProblem.__new__(GAProblem)
    big.n_genes = gp.n_genes * multiplier
    big.n_alleles = np.tile(gp.n_alleles, multiplier)
    big.cost_table = np.tile(gp.cost_table, (multiplier, 1))
    big.plant_table = np.tile(gp.plant_table, (multiplier, 1))
    big.plant_index = gp.plant_index
    big.n_plants = gp.n_plants
    big.capacity_arr = gp.capacity_arr
    big.fixed_load_arr = gp.fixed_load_arr
    big.gene_idx = np.arange(big.n_genes)
    big.order_ids = None  # not meaningful for a synthetic tiled instance
    return big
