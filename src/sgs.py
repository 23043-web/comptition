"""
Schedule Generation Scheme (SGS) for RCPSP.
Implements Serial SGS (earliest start) and helper functions.
"""

from __future__ import annotations
from typing import List, Tuple
from src.parser import RCPSPInstance


def compute_earliest_starts(inst: RCPSPInstance) -> List[int]:
    """Compute EST (critical path lower bound) ignoring resource constraints."""
    n = inst.n_jobs
    est = [0] * n
    # Topological order (jobs are already roughly topological in PSPLIB)
    # Use simple DP from source
    changed = True
    while changed:
        changed = False
        for j in range(n):
            for p in inst.predecessors[j]:
                new_est = est[p] + inst.durations[p]
                if new_est > est[j]:
                    est[j] = new_est
                    changed = True
    return est


def compute_latest_finishes(inst: RCPSPInstance, deadline: int) -> List[int]:
    """Compute LFT (latest finish times) for given deadline, ignoring resources."""
    n = inst.n_jobs
    lft = [deadline] * n
    changed = True
    while changed:
        changed = False
        for j in range(n - 1, -1, -1):
            for s in inst.successors[j]:
                new_lft = lft[s] - inst.durations[s]
                if new_lft < lft[j]:
                    lft[j] = new_lft
                    changed = True
    return lft


def serial_sgs(inst: RCPSPInstance, activity_list: List[int]) -> Tuple[List[int], int]:
    """
    Serial Schedule Generation Scheme.
    Given a precedence-feasible activity list (permutation of job indices),
    returns start times and makespan.
    
    activity_list: ordered list of job indices (0-indexed).
    Returns: (start_times, makespan)
    """
    n = inst.n_jobs
    start = [-1] * n
    finish = [-1] * n

    # Build resource usage profile: usage[t][k]
    # We use a dict for sparse representation
    horizon = inst.horizon + 10
    usage = [[0] * inst.n_resources for _ in range(horizon)]

    scheduled = set()

    for job in activity_list:
        p = inst.durations[job]

        # Earliest start from precedence
        est_j = 0
        for pred in inst.predecessors[job]:
            if finish[pred] > est_j:
                est_j = finish[pred]

        # Find earliest feasible start (resource feasible)
        t = est_j
        while True:
            feasible = True
            for tau in range(t, t + p):
                if tau >= horizon:
                    feasible = False
                    break
                for k in range(inst.n_resources):
                    if usage[tau][k] + inst.resources[job][k] > inst.capacities[k]:
                        feasible = False
                        break
                if not feasible:
                    break
            if feasible:
                break
            t += 1

        start[job] = t
        finish[job] = t + p
        scheduled.add(job)

        # Update resource usage
        for tau in range(t, t + p):
            for k in range(inst.n_resources):
                usage[tau][k] += inst.resources[job][k]

    makespan = max(finish)
    return start, makespan


def is_precedence_feasible(activity_list: List[int], inst: RCPSPInstance) -> bool:
    """Check if activity list respects all precedence constraints."""
    position = {job: i for i, job in enumerate(activity_list)}
    for j in range(inst.n_jobs):
        for s in inst.successors[j]:
            if position[j] >= position[s]:
                return False
    return True


def topological_sort(inst: RCPSPInstance) -> List[int]:
    """Return a valid topological ordering (Kahn's algorithm)."""
    from collections import deque
    in_degree = [len(inst.predecessors[j]) for j in range(inst.n_jobs)]
    queue = deque([j for j in range(inst.n_jobs) if in_degree[j] == 0])
    order = []
    while queue:
        j = queue.popleft()
        order.append(j)
        for s in inst.successors[j]:
            in_degree[s] -= 1
            if in_degree[s] == 0:
                queue.append(s)
    return order


if __name__ == "__main__":
    import tarfile
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    from src.parser import parse_sm_string

    tf = tarfile.open("j60.sm.tgz.gz", 'r:gz')
    data = tf.extractfile("j6010_1.sm").read().decode()
    tf.close()

    inst = parse_sm_string(data, "j6010_1")
    topo = topological_sort(inst)
    start, ms = serial_sgs(inst, topo)
    print(f"Topological SGS makespan: {ms}")
    print(f"Reference UB for j6010_1: 85")
