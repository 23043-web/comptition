#!/usr/bin/env python3
"""
solve_instance.py - CLI solver for RCPSP instances (PSPLIB .sm format)

Usage:
    python solve_instance.py --input path/to/inst.sm --output outputs/inst.csv \
                             --seed 42 --time-limit 300 --method gans

Output CSV:
    task_id,start_time
    1,0
    ...
    62,24
    makespan,24
"""

import argparse
import csv
import os
import sys
import time
import tarfile

# Ensure project root is on sys.path for src imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8')


def parse_args():
    parser = argparse.ArgumentParser(description='RCPSP Solver (GANS)')
    parser.add_argument('--input', required=True,
                        help='Path to .sm instance file or name inside .tgz.gz archive')
    parser.add_argument('--output', required=False, default=None,
                        help='Output CSV file path (default: outputs/<instance_name>.csv)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--time-limit', type=float, default=300.0,
                        help='Time limit in seconds (default: 300)')
    parser.add_argument('--method', choices=['gans', 'greedy'], default='gans',
                        help='Solving method: gans (default) or greedy')
    parser.add_argument('--archive', default='data/j60.sm.tgz.gz',
                        help='Path to .tgz.gz archive (used if --input is archive-relative)')
    parser.add_argument('--verbose', action='store_true', help='Verbose output')
    return parser.parse_args()


def load_instance(input_path: str, archive_path: str = None):
    """Load instance from file or archive."""
    from src.parser import parse_sm_string

    if os.path.isfile(input_path):
        with open(input_path, 'r', encoding='utf-8', errors='replace') as f:
            content = f.read()
        name = os.path.splitext(os.path.basename(input_path))[0]
    else:
        # Try to find in archive
        if archive_path and os.path.isfile(archive_path):
            tf = tarfile.open(archive_path, 'r:gz')
            basename = os.path.basename(input_path)
            member = tf.getmember(basename)
            content = tf.extractfile(member).read().decode('utf-8', errors='replace')
            tf.close()
            name = os.path.splitext(basename)[0]
        else:
            raise FileNotFoundError(f"Cannot find instance: {input_path}")

    return parse_sm_string(content, name), name


def save_output(output_path: str, start_times, makespan: int, instance_name: str):
    """Save result to CSV."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['task_id', 'start_time'])
        for j, s in enumerate(start_times):
            writer.writerow([j + 1, s])  # 1-indexed task IDs
        writer.writerow(['makespan', makespan])


def main():
    args = parse_args()

    # Load instance
    try:
        inst, name = load_instance(args.input, args.archive)
    except Exception as e:
        print(f"ERROR loading instance: {e}", file=sys.stderr)
        sys.exit(1)

    if args.output is None:
        args.output = os.path.join('outputs', f'{name}.csv')

    print(f"Instance: {name} | Jobs: {inst.n_jobs} | Resources: {inst.n_resources}")

    t0 = time.time()

    if args.method == 'greedy':
        from src.sgs import serial_sgs, topological_sort
        al = topological_sort(inst)
        start_times, makespan = serial_sgs(inst, al)
    else:
        from src.gans import GANSSolver
        solver = GANSSolver(
            time_limit=args.time_limit,
            seed=args.seed,
            verbose=args.verbose,
            pop_size=60,
            n_offspring=40,
            ns_frequency=5,
            ns_time_per_call=min(3.0, args.time_limit * 0.05),
        )
        start_times, makespan = solver.solve(inst)

    elapsed = time.time() - t0
    print(f"Makespan: {makespan} | Time: {elapsed:.2f}s")

    save_output(args.output, start_times, makespan, name)
    print(f"Output saved to: {args.output}")


if __name__ == '__main__':
    main()
