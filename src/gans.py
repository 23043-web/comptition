"""
GANS: Genetic Algorithm with Neighborhood Search for RCPSP.
Based on Goncharov (2025) - arXiv:2502.18330

Key components:
1. Resource ranking via cumulative relaxation
2. Dense gene identification
3. Crossover A (leading dense-gene based)
4. Crossover B (block/outgoing network based)
5. Mutation: swap + relocation
6. Neighborhood Search with Tabu list
"""

from __future__ import annotations
import random
import time
import copy
from typing import List, Tuple, Optional, Set
from src.parser import RCPSPInstance
from src.sgs import serial_sgs, compute_earliest_starts, compute_latest_finishes, topological_sort
from src.utils import priority_rule_order, random_activity_list, swap_if_feasible, relocate_if_feasible


# ---------------------------------------------------------------------------
# Resource ranking via cumulative relaxation
# ---------------------------------------------------------------------------

def rank_resources(inst: RCPSPInstance, schedule_start: List[int]) -> List[float]:
    """
    Compute resource scarcity weights w_k.
    More scarce (less remaining balance) = higher weight.
    Based on the cumulative-resource relaxed schedule.
    Uses total consumption vs capacity ratio as scarcity metric.
    Returns weights w_k normalized so sum = n_resources.
    """
    K = inst.n_resources
    n = inst.n_jobs

    # Compute remaining unused balance for each resource
    # using the given schedule
    total_capacity = [inst.capacities[k] * max(schedule_start) for k in range(K)]
    total_used = [0] * K

    for j in range(n):
        for k in range(K):
            total_used[k] += inst.resources[j][k] * inst.durations[j]

    # Usage ratio (higher = more scarce = more important)
    ratios = []
    for k in range(K):
        if total_capacity[k] > 0:
            ratios.append(total_used[k] / total_capacity[k])
        else:
            ratios.append(0.0)

    # Normalize so that weights sum to K
    total = sum(ratios)
    if total == 0:
        return [1.0] * K
    weights = [r / total * K for r in ratios]
    return weights


# ---------------------------------------------------------------------------
# Dense gene identification
# ---------------------------------------------------------------------------

def find_dense_genes(inst: RCPSPInstance, start: List[int], weights: List[float],
                     threshold_R: float = 0.5) -> List[List[int]]:
    """
    For a given schedule, identify dense genes: sets of activities executing
    at time intervals where weighted resource utilization exceeds threshold.
    
    Returns list of dense genes (each is a set of job indices).
    """
    if not start or max(start[:-1]) == 0:
        return []

    K = inst.n_resources
    makespan = max(start[j] + inst.durations[j] for j in range(inst.n_jobs))

    dense_genes = []
    current_gene = set()
    current_weight = float('inf')

    for t in range(makespan):
        # Find jobs executing at time t
        active = [j for j in range(inst.n_jobs)
                  if start[j] <= t < start[j] + inst.durations[j]]

        if not active:
            if current_gene:
                dense_genes.append((current_weight, sorted(current_gene)))
                current_gene = set()
                current_weight = float('inf')
            continue

        # Weighted residual
        vt = sum(
            (inst.capacities[k] - sum(inst.resources[j][k] for j in active)) * weights[k] / max(inst.capacities[k], 1)
            for k in range(K)
        )

        if vt < threshold_R:
            current_gene.update(active)
            current_weight = min(current_weight, vt)
        else:
            if current_gene:
                dense_genes.append((current_weight, sorted(current_gene)))
                current_gene = set()
                current_weight = float('inf')

    if current_gene:
        dense_genes.append((current_weight, sorted(current_gene)))

    # Sort by weight (ascending = denser)
    dense_genes.sort(key=lambda x: x[0])
    return [gene for _, gene in dense_genes]


# ---------------------------------------------------------------------------
# Crossover operators
# ---------------------------------------------------------------------------

def crossover_A(al1: List[int], al2: List[int], inst: RCPSPInstance,
                genes1: List[List[int]], genes2: List[List[int]],
                rng: random.Random) -> List[int]:
    """
    Crossover A from Goncharov (2025):
    Build offspring by greedily selecting dense genes from parent chromosomes.
    The leading gene (lowest weight = densest) is selected first from either parent.
    """
    n = inst.n_jobs
    added = set()
    offspring = []

    # Copy gene списки
    g1 = [list(g) for g in genes1]
    g2 = [list(g) for g in genes2]

    # Alternate between parents, picking the denser gene
    ptr1, ptr2 = 0, 0

    while ptr1 < len(g1) or ptr2 < len(g2):
        gene = None
        source = None

        # Find next valid genes (some activities may already be added)
        while ptr1 < len(g1):
            g = [x for x in g1[ptr1] if x not in added]
            if g:
                break
            ptr1 += 1
        while ptr2 < len(g2):
            g = [x for x in g2[ptr2] if x not in added]
            if g:
                break
            ptr2 += 1

        if ptr1 < len(g1) and ptr2 < len(g2):
            # Pick from parent with denser remaining gene (simplified: alternate)
            if rng.random() < 0.5:
                gene = [x for x in g1[ptr1] if x not in added]
                source = 1
                ptr1 += 1
            else:
                gene = [x for x in g2[ptr2] if x not in added]
                source = 2
                ptr2 += 1
        elif ptr1 < len(g1):
            gene = [x for x in g1[ptr1] if x not in added]
            source = 1
            ptr1 += 1
        elif ptr2 < len(g2):
            gene = [x for x in g2[ptr2] if x not in added]
            source = 2
            ptr2 += 1
        else:
            break

        if gene:
            # Add gene activities in order they appear in the source chromosome
            source_al = al1 if source == 1 else al2
            gene_ordered = [x for x in source_al if x in gene]
            for x in gene_ordered:
                if x not in added:
                    offspring.append(x)
                    added.add(x)

    # Add remaining activities in topological order from al1 (shorter duration first)
    remaining = [x for x in al1 if x not in added]
    for x in remaining:
        offspring.append(x)
        added.add(x)

    # Repair precedence if needed
    offspring = repair_precedence(offspring, inst)
    return offspring


def crossover_B(al1: List[int], al2: List[int], inst: RCPSPInstance,
                genes1: List[List[int]], genes2: List[List[int]],
                rng: random.Random) -> List[int]:
    """
    Crossover B: OX-style crossover using a dense gene block from one parent.
    Select a dense gene from parent 1, find corresponding position block in parent 2,
    create offspring preserving relative orders.
    """
    n = inst.n_jobs
    if not genes1:
        return crossover_ox(al1, al2, rng)

    # Select a dense gene from parent 1
    gene = genes1[rng.randint(0, len(genes1) - 1)]
    gene_set = set(gene)

    # Build offspring:
    # 1. Copy activities from al1 that are in gene_set in their al1 order
    # 2. Fill remaining slots with al2 order, skipping gene_set items
    part1 = [x for x in al1 if x in gene_set]
    part2 = [x for x in al2 if x not in gene_set]

    # Insert part1 at a position from al2's block for the gene
    gene_positions = [i for i, x in enumerate(al2) if x in gene_set]
    if gene_positions:
        insert_pos = gene_positions[0]
    else:
        insert_pos = len(part2) // 2

    offspring = part2[:insert_pos] + part1 + part2[insert_pos:]

    offspring = repair_precedence(offspring, inst)
    return offspring


def crossover_ox(al1: List[int], al2: List[int], rng: random.Random) -> List[int]:
    """
    Standard Order Crossover (OX) as fallback.
    """
    n = len(al1)
    i, j = sorted(rng.sample(range(n), 2))
    segment = al1[i:j]
    seg_set = set(segment)
    rest = [x for x in al2 if x not in seg_set]
    offspring = rest[:i] + segment + rest[i:]
    return offspring


def repair_precedence(activity_list: List[int], inst: RCPSPInstance) -> List[int]:
    """
    Repair an activity list to satisfy all precedence constraints.
    Uses insertion sort approach.
    """
    n = len(activity_list)
    result = list(activity_list)

    changed = True
    max_iter = n * n
    iterations = 0
    while changed and iterations < max_iter:
        changed = False
        iterations += 1
        pos = {v: i for i, v in enumerate(result)}
        for j in range(inst.n_jobs):
            for s in inst.successors[j]:
                if pos[j] >= pos[s]:
                    # Move s after j
                    pj, ps = pos[j], pos[s]
                    result.pop(ps)
                    insert_at = result.index(j) + 1
                    result.insert(insert_at, s)
                    pos = {v: i for i, v in enumerate(result)}
                    changed = True
    return result


# ---------------------------------------------------------------------------
# Mutation operator
# ---------------------------------------------------------------------------

def mutate(activity_list: List[int], inst: RCPSPInstance, rng: random.Random,
           n_swaps: int = 3, n_relocations: int = 2) -> List[int]:
    """
    Mutation operator from Goncharov (2025):
    Phase 1: Swap n_swaps random pairs (if precedence feasible)
    Phase 2: Relocate n_relocations random activities
    """
    al = list(activity_list)
    n = len(al)

    # Phase 1: swaps
    for _ in range(n_swaps):
        i, j = rng.sample(range(n), 2)
        swap_if_feasible(al, i, j, inst)

    # Phase 2: relocations
    for _ in range(n_relocations):
        i = rng.randint(0, n - 1)
        j = rng.randint(0, n - 1)
        relocate_if_feasible(al, i, j, inst)

    return al


# ---------------------------------------------------------------------------
# Neighborhood Search (Tabu-based) 
# ---------------------------------------------------------------------------

def neighborhood_search(inst: RCPSPInstance, initial_start: List[int],
                        initial_al: List[int], initial_makespan: int,
                        rng: random.Random, time_limit: float = 5.0,
                        P: int = 8, tabu_tenure: int = 10) -> Tuple[List[int], int, List[int]]:
    """
    NS operator from Goncharov (2025) / Palpant et al. (2004).
    Reschedules a block As_j of P activities around a core activity j.
    Uses Tabu list based on sum of start times.
    
    Returns: (best_start_times, best_makespan, best_activity_list)
    """
    start_time_ns = time.time()
    n = inst.n_jobs
    K = inst.n_resources

    best_start = list(initial_start)
    best_makespan = initial_makespan
    best_al = list(initial_al)

    current_start = list(initial_start)
    current_makespan = initial_makespan
    current_al = list(initial_al)

    tabu_list = []  # list of (TS_value, expiry_iteration)
    tabu_set = {}   # TS -> expiry

    iteration = 0
    no_improve_count = 0
    max_no_improve = 20

    while time.time() - start_time_ns < time_limit and no_improve_count < max_no_improve:
        iteration += 1

        # Expire old tabu entries
        tabu_set = {ts: exp for ts, exp in tabu_set.items() if exp > iteration}

        improved = False
        tried_jobs = set()

        # Try all jobs as core activities (or a random subset for speed)
        candidate_jobs = list(range(1, n - 1))  # exclude source and sink
        rng.shuffle(candidate_jobs)

        for core_j in candidate_jobs[:min(15, len(candidate_jobs))]:
            if time.time() - start_time_ns >= time_limit:
                break

            # Create block As_j using block selection method
            block = create_block(core_j, current_start, inst, P, rng)

            if not block:
                continue

            # Compute time windows for block activities
            est_block, lft_block = compute_time_windows(block, current_start, inst)

            # Free resources used by block activities
            free_resources = compute_free_resources(block, current_start, inst)

            # Reschedule block using random priority list with SGS
            block_al = list(block)
            rng.shuffle(block_al)

            # Apply serial SGS for re-scheduling the block
            new_start = reschedule_block(block, block_al, current_start, est_block, lft_block,
                                          free_resources, inst)

            if new_start is None:
                continue

            # Compute TS (tabu signature) = sum of start times
            ts = sum(new_start)

            if ts in tabu_set:
                continue  # tabu move

            # Compute new makespan
            new_makespan = max(new_start[j] + inst.durations[j] for j in range(n))

            if new_makespan < current_makespan or new_makespan < best_makespan:
                tabu_set[ts] = iteration + tabu_tenure
                current_start = new_start
                current_makespan = new_makespan

                # Rebuild activity list from start times
                current_al = sorted(range(n), key=lambda j: (current_start[j], inst.durations[j]))
                current_al = repair_precedence(current_al, inst)

                if new_makespan < best_makespan:
                    best_makespan = new_makespan
                    best_start = list(new_start)
                    best_al = list(current_al)
                    improved = True
                    no_improve_count = 0
                break
            else:
                tabu_set[ts] = iteration + tabu_tenure
                # Accept non-improving but non-tabu
                current_start = new_start
                current_makespan = new_makespan
                current_al = sorted(range(n), key=lambda j: (current_start[j], inst.durations[j]))
                current_al = repair_precedence(current_al, inst)
                break

        if not improved:
            no_improve_count += 1

    return best_start, best_makespan, best_al


def create_block(j: int, start: List[int], inst: RCPSPInstance, P: int,
                 rng: random.Random) -> List[int]:
    """
    Block selection method (CreateBlock) from Goncharov/Palpant (2004).
    Selects P activities that overlap or are close to activity j.
    """
    n = inst.n_jobs
    sj = start[j]
    pj = inst.durations[j]

    block = [j]
    b = 0
    candidates = list(range(n))
    rng.shuffle(candidates)
    candidates = [i for i in candidates if i != j]

    while len(block) < P:
        found = False
        for i in candidates:
            if i in block:
                continue
            si = start[i]
            pi = inst.durations[i]
            if sj - pi - b <= si <= sj + pj + b:
                block.append(i)
                found = True
                if len(block) >= P:
                    break
        if not found:
            b += 1
            if b > max(start) + 10:
                break

    return block


def compute_time_windows(block: List[int], start: List[int], inst: RCPSPInstance):
    """Compute EST and LFT for each activity in block based on fixed activities."""
    n = inst.n_jobs
    block_set = set(block)

    est = {}
    lft = {}

    for j in block:
        # EST: max finish of predecessors NOT in block
        est_j = 0
        for pred in inst.predecessors[j]:
            if pred not in block_set:
                est_j = max(est_j, start[pred] + inst.durations[pred])
        est[j] = est_j

        # LFT: min start of successors NOT in block
        lft_j = max(start) + sum(inst.durations)
        for succ in inst.successors[j]:
            if succ not in block_set:
                lft_j = min(lft_j, start[succ])
        lft[j] = lft_j

    return est, lft


def compute_free_resources(block: List[int], start: List[int], inst: RCPSPInstance):
    """
    Compute available resources for block activities at each time period.
    Subtracts resources used by non-block activities.
    """
    n = inst.n_jobs
    K = inst.n_resources
    block_set = set(block)
    makespan = max(start[j] + inst.durations[j] for j in range(n)) + 10

    free = [[inst.capacities[k] for k in range(K)] for _ in range(makespan)]

    for j in range(n):
        if j in block_set:
            continue
        for t in range(start[j], start[j] + inst.durations[j]):
            if t < makespan:
                for k in range(K):
                    free[t][k] -= inst.resources[j][k]

    return free


def reschedule_block(block: List[int], block_al: List[int],
                     current_start: List[int], est: dict, lft: dict,
                     free_resources: list, inst: RCPSPInstance) -> Optional[List[int]]:
    """
    Reschedule activities in block using serial SGS within time windows.
    Returns new full start times or None if infeasible.
    """
    n = inst.n_jobs
    K = inst.n_resources
    block_set = set(block)
    new_start = list(current_start)
    horizon = len(free_resources)

    free = [list(row) for row in free_resources]

    scheduled_in_block = {}

    for j in block_al:
        p = inst.durations[j]
        # Earliest start: max(est[j], latest finish of block predecessors)
        t_min = est[j]
        for pred in inst.predecessors[j]:
            if pred in block_set and pred in scheduled_in_block:
                t_min = max(t_min, scheduled_in_block[pred] + inst.durations[pred])

        t_max = lft[j] - p

        if t_min > t_max:
            return None

        # Find earliest feasible t in [t_min, t_max]
        placed = False
        for t in range(t_min, t_max + 1):
            if t + p > horizon:
                break
            feasible = True
            for tau in range(t, t + p):
                for k in range(K):
                    if free[tau][k] < inst.resources[j][k]:
                        feasible = False
                        break
                if not feasible:
                    break
            if feasible:
                new_start[j] = t
                scheduled_in_block[j] = t
                # Update free resources
                for tau in range(t, t + p):
                    for k in range(K):
                        free[tau][k] -= inst.resources[j][k]
                placed = True
                break

        if not placed:
            return None

    return new_start


# ---------------------------------------------------------------------------
# Main GANS Algorithm
# ---------------------------------------------------------------------------

class GANSSolver:
    """
    GANS: Genetic Algorithm with Neighborhood Search for RCPSP.
    Based on Goncharov (2025), arXiv:2502.18330
    """

    def __init__(self,
                 pop_size: int = 60,
                 n_offspring: int = 40,
                 crossover_rate: float = 0.8,
                 n_mutations: int = 3,
                 n_relocations: int = 2,
                 ns_frequency: int = 5,       # run NS every ns_frequency generations
                 ns_time_per_call: float = 2.0,
                 ns_block_size: int = 8,
                 tabu_tenure: int = 10,
                 threshold_R: float = 0.5,
                 time_limit: float = 300.0,
                 seed: int = 42,
                 verbose: bool = False):

        self.pop_size = pop_size
        self.n_offspring = n_offspring
        self.crossover_rate = crossover_rate
        self.n_mutations = n_mutations
        self.n_relocations = n_relocations
        self.ns_frequency = ns_frequency
        self.ns_time_per_call = ns_time_per_call
        self.ns_block_size = ns_block_size
        self.tabu_tenure = tabu_tenure
        self.threshold_R = threshold_R
        self.time_limit = time_limit
        self.seed = seed
        self.verbose = verbose
        self.rng = random.Random(seed)

    def solve(self, inst: RCPSPInstance) -> Tuple[List[int], int]:
        """
        Run GANS on the given instance.
        Returns: (start_times, makespan)
        """
        start_wall = time.time()
        n = inst.n_jobs

        # --- Step 1: Initialize population ---
        population = self._initialize_population(inst)
        # Sort by fitness (makespan ascending)
        population.sort(key=lambda x: x[1])

        best_al, best_start, best_ms = population[0]
        best_ms_global = best_ms
        best_start_global = list(best_start)
        best_al_global = list(best_al)

        if self.verbose:
            print(f"  Init best makespan: {best_ms}")

        generation = 0
        while time.time() - start_wall < self.time_limit:
            generation += 1
            elapsed = time.time() - start_wall

            # --- Step 2: Compute resource weights for current best ---
            weights = rank_resources(inst, best_start_global)

            # --- Step 3: Generate offspring ---
            offspring = []
            parents = population[:self.pop_size]

            for _ in range(self.n_offspring):
                if time.time() - start_wall >= self.time_limit:
                    break

                # Select two parents (tournament)
                p1 = self._tournament_select(parents)
                p2 = self._tournament_select(parents)
                al1, st1, ms1 = p1
                al2, st2, ms2 = p2

                if self.rng.random() < self.crossover_rate:
                    # Compute dense genes
                    genes1 = find_dense_genes(inst, st1, weights, self.threshold_R)
                    genes2 = find_dense_genes(inst, st2, weights, self.threshold_R)

                    # Apply crossover A or B
                    if self.rng.random() < 0.5:
                        child_al = crossover_A(al1, al2, inst, genes1, genes2, self.rng)
                    else:
                        child_al = crossover_B(al1, al2, inst, genes1, genes2, self.rng)
                else:
                    child_al = list(al1)

                # Mutation
                child_al = mutate(child_al, inst, self.rng, self.n_mutations, self.n_relocations)

                # Evaluate
                child_start, child_ms = serial_sgs(inst, child_al)
                offspring.append((child_al, child_start, child_ms))

            # --- Step 4: Select survivors ---
            combined = population + offspring
            combined.sort(key=lambda x: x[1])
            # Keep elites + diversity
            population = combined[:self.pop_size]

            # Update global best
            if population[0][2] < best_ms_global:
                best_al_global = list(population[0][0])
                best_start_global = list(population[0][1])
                best_ms_global = population[0][2]
                if self.verbose:
                    print(f"  Gen {generation}, t={elapsed:.1f}s: new best = {best_ms_global}")

            # --- Step 5: Neighborhood Search (every ns_frequency generations) ---
            if generation % self.ns_frequency == 0:
                ns_time = min(self.ns_time_per_call, self.time_limit - (time.time() - start_wall) - 0.5)
                if ns_time > 0.1:
                    ns_start, ns_ms, ns_al = neighborhood_search(
                        inst, best_start_global, best_al_global, best_ms_global,
                        self.rng, time_limit=ns_time,
                        P=self.ns_block_size, tabu_tenure=self.tabu_tenure
                    )
                    if ns_ms < best_ms_global:
                        best_ms_global = ns_ms
                        best_start_global = ns_start
                        best_al_global = ns_al
                        # Replace worst in population with NS solution
                        population[-1] = (ns_al, ns_start, ns_ms)
                        population.sort(key=lambda x: x[2])
                        if self.verbose:
                            print(f"  Gen {generation}, NS improved: {best_ms_global}")

        if self.verbose:
            print(f"  Final best makespan: {best_ms_global}")

        return best_start_global, best_ms_global

    def _initialize_population(self, inst: RCPSPInstance):
        """Initialize population using multiple priority rules + random."""
        pop = []
        rules = ['SPT', 'LPT', 'LFT', 'MTS', 'TOPO']
        for rule in rules:
            al = priority_rule_order(inst, rule, self.rng)
            start, ms = serial_sgs(inst, al)
            pop.append((al, start, ms))

        # Fill rest with random
        while len(pop) < self.pop_size:
            al = random_activity_list(inst, self.rng)
            start, ms = serial_sgs(inst, al)
            pop.append((al, start, ms))

        return pop

    def _tournament_select(self, population, k: int = 5):
        """Tournament selection: pick k random, return best."""
        candidates = self.rng.sample(population, min(k, len(population)))
        return min(candidates, key=lambda x: x[2])


if __name__ == "__main__":
    import sys
    import tarfile
    sys.stdout.reconfigure(encoding='utf-8')
    from src.parser import parse_sm_string

    tf = tarfile.open("j60.sm.tgz.gz", 'r:gz')
    data = tf.extractfile("j6010_1.sm").read().decode()
    tf.close()

    inst = parse_sm_string(data, "j6010_1")
    solver = GANSSolver(time_limit=30, seed=42, verbose=True, pop_size=30)
    start_times, makespan = solver.solve(inst)
    print(f"GANS makespan: {makespan} (reference UB: 85)")
