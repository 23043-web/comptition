"""
run_batch.py - Batch runner for all j60 RCPSP instances.

Usage:
    python run_batch.py --archive j60.sm.tgz.gz --ref j60hrs.sm \
                        --output-dir outputs/ --workers 4 --time-limit 300

This will run GANS on all 480 j60 instances in parallel.
"""

import argparse
import os
import sys
import csv
import tarfile
import time
import multiprocessing as mp
from functools import partial

# Ensure project root is on sys.path for src imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8')


def solve_one(task, time_limit: float, seed: int, method: str, verbose: bool):
    """Worker function for multiprocessing. Returns (name, makespan, elapsed)."""
    name, content = task
    try:
        from src.parser import parse_sm_string
        inst = parse_sm_string(content, name)

        t0 = time.time()
        if method == 'greedy':
            from src.sgs import serial_sgs, topological_sort
            al = topological_sort(inst)
            start_times, makespan = serial_sgs(inst, al)
        else:
            from src.gans import GANSSolver
            # Use instance-specific seed for reproducibility
            inst_seed = seed ^ hash(name) & 0xFFFFFF
            solver = GANSSolver(
                time_limit=time_limit, seed=inst_seed,
                verbose=verbose, pop_size=60, n_offspring=40,
                ns_frequency=5,
                ns_time_per_call=min(3.0, time_limit * 0.05),
            )
            start_times, makespan = solver.solve(inst)
        elapsed = time.time() - t0
        return name, start_times, makespan, elapsed, None
    except Exception as e:
        return name, None, None, None, str(e)


def save_instance_csv(output_dir: str, name: str, start_times, makespan: int):
    """Save CSV for one instance."""
    output_path = os.path.join(output_dir, f"{name}.csv")
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['task_id', 'start_time'])
        for j, s in enumerate(start_times):
            writer.writerow([j + 1, s])
        writer.writerow(['makespan', makespan])


def main():
    parser = argparse.ArgumentParser(description='RCPSP Batch Runner')
    parser.add_argument('--archive', default='data/j60.sm.tgz.gz',
                        help='Path to j60.sm.tgz.gz archive')
    parser.add_argument('--ref', default='data/j60hrs.sm',
                        help='Reference solutions file (j60hrs.sm)')
    parser.add_argument('--output-dir', default='outputs/',
                        help='Directory to store output CSVs')
    parser.add_argument('--workers', type=int, default=4,
                        help='Number of parallel workers')
    parser.add_argument('--time-limit', type=float, default=300.0,
                        help='Time limit per instance in seconds')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--method', choices=['gans', 'greedy'], default='gans')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--limit', type=int, default=None,
                        help='Limit number of instances (for testing)')
    parser.add_argument('--open-only', action='store_true',
                        help='Only run on open instances (LB < UB) - requires --ref')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load reference solutions if needed
    ref_solutions = {}
    if args.open_only and os.path.isfile(args.ref):
        from src.parser import load_reference_solutions
        _, ref_solutions = load_reference_solutions(args.ref)
        print(f"Loaded {len(ref_solutions)} reference solutions")

    # Load all instances from archive
    print(f"Loading instances from {args.archive}...")
    tf = tarfile.open(args.archive, 'r:gz')
    all_names = sorted(tf.getnames())
    tasks = []
    for fname in all_names:
        name = os.path.splitext(fname)[0]
        if args.open_only and name in ref_solutions:
            # For open instances we need LB from PSPLIB lb file
            # Without lb file, we run on all instances
            pass
        content = tf.extractfile(fname).read().decode('utf-8', errors='replace')
        tasks.append((name, content))
    tf.close()

    if args.limit:
        tasks = tasks[:args.limit]

    print(f"Total instances to solve: {len(tasks)}")
    print(f"Method: {args.method}, Time limit: {args.time_limit}s, Workers: {args.workers}")

    start_wall = time.time()
    solved = 0
    errors = 0
    results_log = []

    if args.workers == 1:
        # Sequential for easier debugging
        for task in tasks:
            name, start_times, makespan, elapsed, err = solve_one(
                task, args.time_limit, args.seed, args.method, args.verbose)
            if err:
                print(f"  ERROR [{name}]: {err}")
                errors += 1
            else:
                save_instance_csv(args.output_dir, name, start_times, makespan)
                ref_ub = ref_solutions.get(name, '?')
                improved = makespan < ref_ub if isinstance(ref_ub, int) else False
                marker = ' *** IMPROVED ***' if improved else ''
                print(f"  [{solved + 1}/{len(tasks)}] {name}: {makespan} (ref={ref_ub}) {elapsed:.1f}s{marker}")
                solved += 1
                results_log.append({'name': name, 'makespan': makespan, 'ref': ref_ub, 'time': elapsed})
    else:
        # Parallel processing
        worker_fn = partial(solve_one, time_limit=args.time_limit, seed=args.seed,
                           method=args.method, verbose=False)
        with mp.Pool(processes=args.workers) as pool:
            for i, result in enumerate(pool.imap_unordered(worker_fn, tasks)):
                name, start_times, makespan, elapsed, err = result
                if err:
                    print(f"  ERROR [{name}]: {err}")
                    errors += 1
                else:
                    save_instance_csv(args.output_dir, name, start_times, makespan)
                    ref_ub = ref_solutions.get(name, '?')
                    improved = makespan < ref_ub if isinstance(ref_ub, int) else False
                    marker = ' *** IMPROVED ***' if improved else ''
                    print(f"  [{i+1}/{len(tasks)}] {name}: {makespan} (ref={ref_ub}) {elapsed:.1f}s{marker}")
                    solved += 1
                    results_log.append({'name': name, 'makespan': makespan, 'ref': ref_ub, 'time': elapsed})

    total_time = time.time() - start_wall
    print(f"\n{'='*60}")
    print(f"Batch complete! Solved: {solved}, Errors: {errors}")
    print(f"Total wall time: {total_time:.1f}s")

    # Save batch summary
    log_path = os.path.join(args.output_dir, 'batch_log.csv')
    if results_log:
        with open(log_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['name', 'makespan', 'ref', 'time'])
            writer.writeheader()
            writer.writerows(results_log)
        print(f"Batch log saved to: {log_path}")

    print("\nRun evaluator.py to compare with reference solutions:")
    print(f"  python scripts/evaluator.py --ref {args.ref} --outputs {args.output_dir}")


if __name__ == '__main__':
    main()
