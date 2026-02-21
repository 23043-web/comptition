"""
evaluator.py - Compare RCPSP solver outputs against reference solutions (j60hrs.sm).

Usage:
    python evaluator.py --ref j60hrs.sm --outputs outputs/ [--open-only]
"""

import os
import csv
import argparse
import sys

# Ensure project root is on sys.path for src imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8')


def load_reference_solutions(ref_path: str):
    """Parse j60hrs.sm. Returns dict: {instance_name: ub}."""
    solutions = {}
    with open(ref_path, 'r', encoding='utf-8', errors='replace') as f:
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
                    # Match naming convention: j60{par}_{inst}
                    key = f"j60{par}_{inst}"
                    solutions[key] = makespan
                except ValueError:
                    continue
    return solutions


def load_output_csv(filepath: str):
    """Load a solver output CSV. Returns makespan or None."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if row and row[0] == 'makespan':
                    return int(row[1])
    except Exception:
        pass
    return None


def evaluate_outputs(output_dir: str, ref_solutions: dict, open_only: bool = False):
    """
    Compare all CSV outputs in output_dir against reference solutions.
    Returns list of result dicts.
    """
    results = []
    if not os.path.isdir(output_dir):
        return results

    for filename in sorted(os.listdir(output_dir)):
        if not filename.endswith('.csv'):
            continue
        instance_name = filename.replace('.csv', '')
        filepath = os.path.join(output_dir, filename)
        makespan = load_output_csv(filepath)

        if makespan is None:
            continue

        ref_ub = ref_solutions.get(instance_name)
        if ref_ub is None:
            continue

        improved = makespan < ref_ub
        if open_only and not improved:
            continue

        results.append({
            'Instance': instance_name,
            'Type': 'HEUR',
            'Valeur': makespan,
            'Ancienne Valeur': ref_ub,
            'Amelioration': '✓ YES' if improved else 'NO',
            'Gap%': f"{(makespan - ref_ub) / ref_ub * 100:+.2f}%"
        })

    return results


def print_results_table(results: list, show_all: bool = True):
    """Print a formatted results table to stdout."""
    improved = [r for r in results if r['Amelioration'] == '✓ YES']
    print(f"\n{'='*90}")
    print(f"{'INSTANCE':<20} {'SOLVER':>8} {'REFERENCE':>10} {'GAP%':>8} {'IMPROVED':>10}")
    print(f"{'='*90}")

    for r in results:
        marker = ' *** IMPROVED ***' if r['Amelioration'] == '✓ YES' else ''
        print(f"{r['Instance']:<20} {r['Valeur']:>8} {r['Ancienne Valeur']:>10} {r['Gap%']:>8}{marker}")

    print(f"{'='*90}")
    print(f"Total evaluated: {len(results)}")
    print(f"Improved over reference: {len(improved)}")
    if results:
        avg_makespan = sum(r['Valeur'] for r in results) / len(results)
        avg_ref = sum(r['Ancienne Valeur'] for r in results) / len(results)
        avg_gap = (avg_makespan - avg_ref) / avg_ref * 100
        print(f"Average gap vs reference: {avg_gap:+.2f}%")


def save_summary_csv(results: list, output_path: str):
    """Save summary to CSV."""
    if not results:
        return
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"\nSummary saved to: {output_path}")


def save_improvement_table(results: list, output_path: str):
    """Save improvement table in competition format."""
    improved = [r for r in results if r['Amelioration'] == '✓ YES']
    if not improved:
        print("No improvements found over reference solutions.")
        return

    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Instance', 'Type Solution (LB/OPT/HEUR)',
            'Valeur', 'Technique de résolution',
            'Temps d\'exécution', 'Caractéristique machine', 'Ancienne Valeur'
        ])
        for r in improved:
            writer.writerow([
                r['Instance'], 'HEUR',
                r['Valeur'], 'GANS (Goncharov 2025)',
                '-', 'Python 3.13, Windows 10',
                r['Ancienne Valeur']
            ])
    print(f"Improvement table saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='RCPSP Results Evaluator')
    parser.add_argument('--ref', default='data/j60hrs.sm', help='Reference solutions file')
    parser.add_argument('--outputs', default='outputs/', help='Output directory with CSV files')
    parser.add_argument('--open-only', action='store_true', help='Show only improved instances')
    parser.add_argument('--save-summary', default='outputs/summary.csv')
    parser.add_argument('--save-improvements', default='outputs/improvements.csv')
    args = parser.parse_args()

    print(f"Loading reference solutions from: {args.ref}")
    ref = load_reference_solutions(args.ref)
    print(f"Reference solutions loaded: {len(ref)} instances")

    print(f"\nEvaluating outputs in: {args.outputs}")
    results = evaluate_outputs(args.outputs, ref, open_only=args.open_only)

    if not results:
        print("No CSV output files found or no matches with reference.")
        return

    print_results_table(results)
    save_summary_csv(results, args.save_summary)
    save_improvement_table(results, args.save_improvements)


if __name__ == '__main__':
    main()
