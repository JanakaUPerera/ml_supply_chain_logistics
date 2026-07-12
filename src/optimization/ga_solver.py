"""Genetic Algorithm solver for the plant-to-order assignment problem.

Chromosome: integer vector, one gene per flexible order; gene value indexes
into that order's OWN feasible-plant list (not a global plant list), so
product/VMI compatibility is satisfied by construction — only capacity can
be violated, and is handled as a penalty term in the fitness function.

Consumes the output of src.optimization.data_prep.prepare_problem(). All
operators and the greedy construction were validated interactively in
notebooks/03_genetic_algorithm.ipynb before being consolidated here — see
that notebook for the experiments (hyperparameter search, convergence plot,
and the finding that greedy construction outperforms vanilla GA search on
this instance).
"""

from __future__ import annotations

import numpy as np

PENALTY_WEIGHT_DEFAULT = 5000


class GAProblem:
    """Array-based representation of the flexible-order assignment problem.

    Built once from data_prep.prepare_problem()'s output and reused across
    fitness evaluations, GA runs, and the greedy construction — avoids
    per-call dict lookups over 1,800+ genes.
    """

    def __init__(self, problem: dict):
        order_ids = problem["flexible_order_ids"]
        cost_matrix = problem["cost_matrix"]
        capacity = problem["capacity"]
        fixed_load = problem["fixed_load"]

        self.order_ids = order_ids
        self.n_genes = len(order_ids)

        candidates = [list(cost_matrix[oid].keys()) for oid in order_ids]
        self.n_alleles = np.array([len(c) for c in candidates])

        all_plants = sorted(set(p for plist in candidates for p in plist) | set(fixed_load.index))
        self.plant_index = {p: i for i, p in enumerate(all_plants)}
        self.n_plants = len(all_plants)

        max_alleles = int(self.n_alleles.max())
        self.cost_table = np.full((self.n_genes, max_alleles), np.inf)
        self.plant_table = np.full((self.n_genes, max_alleles), -1, dtype=int)
        for i, oid in enumerate(order_ids):
            for j, p in enumerate(candidates[i]):
                self.cost_table[i, j] = cost_matrix[oid][p]
                self.plant_table[i, j] = self.plant_index[p]

        self.capacity_arr = np.array([capacity.get(p, 0) for p in all_plants])
        self.fixed_load_arr = np.array([fixed_load.get(p, 0) for p in all_plants])
        self.gene_idx = np.arange(self.n_genes)

    def subset(self, n_subset: int, seed: int = 42) -> "GAProblem":
        """A smaller synthetic instance (random subset of genes) for scalability testing.

        Capacity/fixed load stay at full-network values — this measures how GA
        runtime and solution quality scale with gene count on a comparable-difficulty
        landscape, not a real partial network (fewer genes competing for the same
        slack systematically lowers achievable violation — expected, not a bug).
        """
        rng_sub = np.random.default_rng(seed)
        idx = np.sort(rng_sub.choice(self.n_genes, size=n_subset, replace=False))

        sub = GAProblem.__new__(GAProblem)
        sub.order_ids = [self.order_ids[i] for i in idx]
        sub.n_genes = n_subset
        sub.n_alleles = self.n_alleles[idx]
        sub.plant_index = self.plant_index
        sub.n_plants = self.n_plants
        sub.cost_table = self.cost_table[idx]
        sub.plant_table = self.plant_table[idx]
        sub.capacity_arr = self.capacity_arr
        sub.fixed_load_arr = self.fixed_load_arr
        sub.gene_idx = np.arange(n_subset)
        return sub


def decode_costs(problem: GAProblem, pop: np.ndarray) -> np.ndarray:
    return problem.cost_table[problem.gene_idx, pop].sum(axis=1)


def plant_loads(problem: GAProblem, pop: np.ndarray) -> np.ndarray:
    plants_assigned = problem.plant_table[problem.gene_idx, pop]
    loads = np.zeros((pop.shape[0], problem.n_plants), dtype=int)
    for row in range(pop.shape[0]):
        loads[row] = np.bincount(plants_assigned[row], minlength=problem.n_plants)
    return loads


def fitness(problem: GAProblem, pop: np.ndarray, penalty_weight: float = PENALTY_WEIGHT_DEFAULT):
    """Returns (fitness, cost, violation) — fitness = cost + penalty_weight * violation."""
    costs = decode_costs(problem, pop)
    loads = plant_loads(problem, pop)
    total_load = problem.fixed_load_arr + loads
    violations = np.maximum(0, total_load - problem.capacity_arr).sum(axis=1)
    return costs + penalty_weight * violations, costs, violations


def greedy_capacity_aware(problem: GAProblem) -> np.ndarray:
    """Construct an assignment by processing genes in order of cost spread
    (largest first) and picking, per gene, the cheapest candidate plant that
    still has remaining slack — falling back to cheapest overall once none does.

    Found empirically (notebook 03) to outperform vanilla GA search from both
    random initialization and as a seed — GA could not improve on this
    construction even under an aggressive mutation-rate stress test, because
    the network's structural capacity shortfall (see data_prep / WORK_PLAN)
    makes almost every cost-improving gene flip also trip a capacity penalty.
    """
    remaining = problem.capacity_arr.astype(float) - problem.fixed_load_arr
    assignment = np.zeros(problem.n_genes, dtype=int)

    valid_costs = np.where(np.isinf(problem.cost_table), np.nan, problem.cost_table)
    spread = np.nanmax(valid_costs, axis=1) - np.nanmin(valid_costs, axis=1)
    order_sequence = np.argsort(-spread)

    for g in order_sequence:
        best_allele, best_score = None, None
        for a in range(problem.n_alleles[g]):
            p = problem.plant_table[g, a]
            cost = problem.cost_table[g, a]
            has_slack = remaining[p] > 0
            score = (not has_slack, cost)  # candidates with slack sort first; cheapest wins within each group
            if best_score is None or score < best_score:
                best_score, best_allele = score, a
        assignment[g] = best_allele
        remaining[problem.plant_table[g, best_allele]] -= 1

    return assignment


def tournament_selection(pop: np.ndarray, fit: np.ndarray, rng: np.random.Generator, k: int = 3) -> np.ndarray:
    n = pop.shape[0]
    selected = np.empty_like(pop)
    for i in range(n):
        contenders = rng.integers(0, n, size=k)
        selected[i] = pop[contenders[np.argmin(fit[contenders])]]
    return selected


def uniform_crossover(parents: np.ndarray, crossover_prob: float, rng: np.random.Generator, n_genes: int) -> np.ndarray:
    n = parents.shape[0]
    children = parents.copy()
    for i in range(0, n - 1, 2):
        if rng.random() < crossover_prob:
            mask = rng.random(n_genes) < 0.5
            children[i, mask], children[i + 1, mask] = parents[i + 1, mask], parents[i, mask]
    return children


def mutate(pop: np.ndarray, mutation_prob: float, n_alleles: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    mask = rng.random(pop.shape) < mutation_prob
    random_alleles = rng.integers(0, n_alleles, size=pop.shape)
    return np.where(mask, random_alleles, pop)


def apply_elitism(old_pop: np.ndarray, old_fit: np.ndarray, new_pop: np.ndarray, n_elite: int = 2) -> np.ndarray:
    elite_idx = np.argsort(old_fit)[:n_elite]
    new_pop[:n_elite] = old_pop[elite_idx]
    return new_pop


def run_ga(
    problem: GAProblem,
    pop_size: int,
    n_generations: int,
    crossover_prob: float,
    mutation_prob: float,
    n_elite: int = 2,
    patience: int = 30,
    seed: int = 42,
    seed_individuals: list[np.ndarray] | None = None,
    penalty_weight: float = PENALTY_WEIGHT_DEFAULT,
    verbose: bool = False,
) -> dict:
    """Full GA loop: tournament selection, uniform crossover, random-reset mutation,
    elitism, early stopping on no-improvement. Returns the best individual found and
    per-generation fitness history for convergence analysis."""
    rng = np.random.default_rng(seed)
    population = rng.integers(0, problem.n_alleles, size=(pop_size, problem.n_genes))
    if seed_individuals is not None:
        for i, ind in enumerate(seed_individuals):
            population[i] = ind

    best_fitness_history: list[float] = []
    mean_fitness_history: list[float] = []
    best_overall, best_overall_fitness = None, np.inf
    no_improve, gen = 0, 0

    for gen in range(n_generations):
        fit, _, _ = fitness(problem, population, penalty_weight)
        gen_best_idx = np.argmin(fit)

        if fit[gen_best_idx] < best_overall_fitness - 1e-6:
            best_overall_fitness = fit[gen_best_idx]
            best_overall = population[gen_best_idx].copy()
            no_improve = 0
        else:
            no_improve += 1

        best_fitness_history.append(float(fit.min()))
        mean_fitness_history.append(float(fit.mean()))

        if no_improve >= patience:
            if verbose:
                print(f"Early stop at generation {gen}")
            break

        parents = tournament_selection(population, fit, rng, k=3)
        children = uniform_crossover(parents, crossover_prob, rng, problem.n_genes)
        mutated = mutate(children, mutation_prob, problem.n_alleles, rng)
        population = apply_elitism(population, fit, mutated, n_elite)

    return {
        "best_individual": best_overall,
        "best_fitness": best_overall_fitness,
        "best_fitness_history": best_fitness_history,
        "mean_fitness_history": mean_fitness_history,
        "generations_run": gen + 1,
    }
