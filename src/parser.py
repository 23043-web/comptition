"""
PSPLIB .sm file parser for RCPSP instances.
Parses the standard Patterson/PSPLIB format used in j60.sm, j90.sm, j120.sm datasets.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple
import re


@dataclass
class RCPSPInstance:
    """Holds all data for a single RCPSP instance."""
    name: str = ""
    n_jobs: int = 0           # total jobs including source (0) and sink (n+1)
    n_resources: int = 0
    horizon: int = 0
    capacities: List[int] = field(default_factory=list)   # R_k for each resource k
    durations: List[int] = field(default_factory=list)    # p_j for each job j (0-indexed)
    successors: List[List[int]] = field(default_factory=list)  # successors[j] = list of successor job indices (0-indexed)
    resources: List[List[int]] = field(default_factory=list)   # resources[j][k] = r_{jk}
    # derived
    predecessors: List[List[int]] = field(default_factory=list)


def parse_sm_string(content: str, name: str = "") -> RCPSPInstance:
    """
    Parse PSPLIB .sm format content string into an RCPSPInstance.
    Jobs are 0-indexed internally (job 1 in file → index 0).
    """
    inst = RCPSPInstance(name=name)
    lines = content.splitlines()

    # ---- Header section ----
    for line in lines:
        line = line.strip()
        if line.startswith("jobs (incl. supersource/sink"):
            inst.n_jobs = int(re.search(r'\d+', line.split(':')[1]).group())
        elif line.startswith("horizon"):
            inst.horizon = int(re.search(r'\d+', line.split(':')[1]).group())
        elif "- renewable" in line:
            inst.n_resources = int(re.search(r'\d+', line.split(':')[1]).group())

    n = inst.n_jobs

    # ---- Precedence relations ----
    inst.successors = [[] for _ in range(n)]
    prec_section = False
    resource_section = False

    for line in lines:
        stripped = line.strip()

        if 'PRECEDENCE RELATIONS' in stripped:
            prec_section = True
            continue
        if 'REQUESTS/DURATIONS' in stripped:
            prec_section = False
            resource_section = True
            continue
        if 'RESOURCEAVAILABILITIES' in stripped or 'RESOURCE AVAILABILITIES' in stripped:
            resource_section = False
            continue

        if prec_section:
            # Skip header lines
            if stripped.startswith('jobnr') or stripped.startswith('-') or stripped == '':
                continue
            parts = stripped.split()
            if len(parts) < 3:
                continue
            try:
                job_id = int(parts[0]) - 1   # 0-indexed
                # parts[1] = #modes, parts[2] = #successors, parts[3:] = successor ids
                n_succ = int(parts[2])
                succ_ids = [int(x) - 1 for x in parts[3:3 + n_succ]]
                if 0 <= job_id < n:
                    inst.successors[job_id] = succ_ids
            except (ValueError, IndexError):
                continue

        if resource_section:
            # Lines: jobnr  mode  duration  r1 r2 r3 r4 ...
            if stripped.startswith('jobnr') or stripped.startswith('-') or stripped == '':
                continue
            # Check for resource availability line (no job number, just resource values)
            # Resource availability section comes AFTER request/durations

    # ---- Resource requirements and durations ----
    inst.durations = [0] * n
    inst.resources = [[0] * inst.n_resources for _ in range(n)]

    req_section = False
    avail_section = False

    for line in lines:
        stripped = line.strip()

        if 'REQUESTS/DURATIONS' in stripped:
            req_section = True
            avail_section = False
            continue
        if 'RESOURCEAVAILABILITIES' in stripped or 'RESOURCE AVAILABILITIES' in stripped:
            req_section = False
            avail_section = True
            continue

        if req_section:
            if stripped.startswith('jobnr') or stripped.startswith('-') or stripped == '':
                continue
            parts = stripped.split()
            if len(parts) < 3 + inst.n_resources:
                continue
            try:
                job_id = int(parts[0]) - 1  # 0-indexed
                # mode = parts[1] (always 1 for single mode)
                duration = int(parts[2])
                res_req = [int(parts[3 + k]) for k in range(inst.n_resources)]
                if 0 <= job_id < n:
                    inst.durations[job_id] = duration
                    inst.resources[job_id] = res_req
            except (ValueError, IndexError):
                continue

        if avail_section:
            if stripped.startswith('R') or stripped == '':
                continue
            parts = stripped.split()
            if len(parts) >= inst.n_resources:
                try:
                    inst.capacities = [int(x) for x in parts[:inst.n_resources]]
                except ValueError:
                    continue

    # Build predecessor lists
    inst.predecessors = [[] for _ in range(n)]
    for j in range(n):
        for s in inst.successors[j]:
            if 0 <= s < n:
                inst.predecessors[s].append(j)

    return inst


def load_reference_solutions(ref_path: str) -> dict:
    """
    Parse j60hrs.sm to get best known UBs.
    Returns dict: {(par, inst): makespan}
    Also returns named dict: {'j60{par}_{inst}': makespan}
    """
    solutions = {}
    named = {}
    with open(ref_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('solutionlist') or line.startswith('===') or line.startswith('Par'):
                continue
            parts = line.split()
            if len(parts) >= 3:
                try:
                    par = int(parts[0])
                    inst = int(parts[1])
                    makespan = int(parts[2])
                    solutions[(par, inst)] = makespan
                    named[f"j60{par}_{inst}"] = makespan
                except ValueError:
                    continue
    return solutions, named


if __name__ == "__main__":
    import tarfile
    import sys
    sys.stdout.reconfigure(encoding='utf-8')

    tgz_path = "j60.sm.tgz.gz"
    tf = tarfile.open(tgz_path, 'r:gz')
    data = tf.extractfile("j6010_1.sm").read().decode()
    tf.close()

    inst = parse_sm_string(data, name="j6010_1")
    print(f"Instance: {inst.name}")
    print(f"Jobs: {inst.n_jobs}, Resources: {inst.n_resources}, Horizon: {inst.horizon}")
    print(f"Capacities: {inst.capacities}")
    print(f"First 5 durations: {inst.durations[:5]}")
    print(f"Last job (sink) duration: {inst.durations[-1]}")
    print(f"Successors of job 0 (source): {inst.successors[0]}")
    print(f"Predecessors of last job (sink): {inst.predecessors[-1]}")
