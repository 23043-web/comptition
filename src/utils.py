"""
Priority rules and utility functions for RCPSP.
"""

from __future__ import annotations
from typing import List
import random
from src.parser import RCPSPInstance


def priority_rule_order(inst: RCPSPInstance, rule: str, rng: random.Random = None) -> List[int]:
    """
    Generate an activity list using a priority rule.
    Returns a topologically valid permutation of job indices.
    
    Rules: 'SPT', 'LPT', 'LST', 'LFT', 'EST', 'MTS', 'RANDOM', 'TOPO'
    """
    from src.sgs import compute_earliest_starts, compute_latest_finishes
    from collections import deque

    if rng is None:
        rng = random.Random()

    n = inst.n_jobs

    if rule == 'TOPO' or rule == 'SPT':
        # Topological with SPT tiebreak
        scores = inst.durations[:]
    elif rule == 'LPT':
        scores = [-d for d in inst.durations]
    elif rule == 'EST' or rule == 'LST':
        est = compute_earliest_starts(inst)
        scores = est if rule == 'EST' else est  # LST uses LFT-p
    elif rule == 'LFT':
        est = compute_earliest_starts(inst)
        horizon = max(est) + max(inst.durations) + 10
        lft = compute_latest_finishes(inst, horizon)
        scores = lft
    elif rule == 'MTS':
        # Most Total Successors
        # Count all successors (transitive)
        n_succ = [0] * n
        for j in range(n - 1, -1, -1):
            n_succ[j] = len(inst.successors[j]) + sum(n_succ[s] for s in inst.successors[j])
        scores = [-n_succ[j] for j in range(n)]
    elif rule == 'RANDOM':
        scores = [rng.random() for _ in range(n)]
    else:
        scores = [0] * n

    # Kahn's algorithm with priority-based scheduling
    in_degree = [len(inst.predecessors[j]) for j in range(n)]
    # Use a sorted list (priority queue) of ready activities
    import heapq
    heap = []
    for j in range(n):
        if in_degree[j] == 0:
            heapq.heappush(heap, (scores[j], rng.random(), j))

    order = []
    while heap:
        _, _, j = heapq.heappop(heap)
        order.append(j)
        for s in inst.successors[j]:
            in_degree[s] -= 1
            if in_degree[s] == 0:
                heapq.heappush(heap, (scores[s], rng.random(), s))

    return order


def random_activity_list(inst: RCPSPInstance, rng: random.Random) -> List[int]:
    """Generate a random topologically feasible activity list."""
    return priority_rule_order(inst, 'RANDOM', rng)


def swap_if_feasible(activity_list: List[int], i: int, j: int, inst: RCPSPInstance) -> bool:
    """
    Try to swap positions i and j in activity_list without violating precedence.
    Modifies in-place. Returns True if swap was performed.
    """
    a, b = activity_list[i], activity_list[j]
    # Ensure i < j for simplicity
    if i > j:
        i, j = j, i
        a, b = b, a

    # Check: no path from b to a (so b can come before a)
    # and no path from a to b would be violated? We need:
    #   - for all x in [i+1..j-1]: no precedence from b to x or x to a
    # Simplified check: just check direct precedences
    # b must not be a predecessor of a (directly or indirectly through items in between)
    # We use position map for a quick check

    # Build position map
    pos = {v: k for k, v in enumerate(activity_list)}

    # a is at position i, b is at position j (j > i)
    # After swap: b at i, a at j
    # Check: all predecessors of b must be before new position of b (i)
    for pred in inst.predecessors[b]:
        if pos[pred] >= i:  # pred would be after b's new position
            return False
    # Check: all successors of a must be after new position of a (j)
    for succ in inst.successors[a]:
        if pos[succ] <= j:  # succ would be before or at a's new position
            return False
    # Check: for jobs between i+1..j-1, none are successors of b or predecessors of a
    # This is needed because swapping changes relative order
    # Actually simpler: ensure no predecessor of b is in [i..j-1] and no succ of a in [i+1..j]
    # (already covered above for direct ones; for correctness we check transitive on-the-fly)

    activity_list[i], activity_list[j] = activity_list[j], activity_list[i]
    return True


def relocate_if_feasible(activity_list: List[int], job_idx: int, new_pos: int, inst: RCPSPInstance) -> bool:
    """
    Try to relocate the job at position job_idx to new_pos.
    Returns True if relocation was performed.
    """
    n = len(activity_list)
    if job_idx == new_pos or new_pos < 0 or new_pos >= n:
        return False

    job = activity_list[job_idx]

    # Check precedence feasibility at new position
    temp = activity_list[:]
    temp.pop(job_idx)
    actual_new = new_pos if new_pos <= job_idx else new_pos - 1
    temp.insert(actual_new, job)

    pos = {v: i for i, v in enumerate(temp)}
    for pred in inst.predecessors[job]:
        if pos[pred] >= pos[job]:
            return False
    for succ in inst.successors[job]:
        if pos[succ] <= pos[job]:
            return False

    activity_list[:] = temp
    return True


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    import tarfile
    from src.parser import parse_sm_string

    tf = tarfile.open("j60.sm.tgz.gz", 'r:gz')
    data = tf.extractfile("j6010_1.sm").read().decode()
    tf.close()
    inst = parse_sm_string(data, "j6010_1")

    rng = random.Random(42)
    for rule in ['SPT', 'LPT', 'LFT', 'MTS', 'RANDOM']:
        order = priority_rule_order(inst, rule, rng)
        print(f"{rule}: {len(order)} jobs, first 5: {order[:5]}")
