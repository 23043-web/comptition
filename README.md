# RCPSP Competition Solver — GANS

**Resource-Constrained Project Scheduling Problem** solver implementing the hybrid **GANS** (Genetic Algorithm + Neighborhood Search) algorithm from Goncharov (2025), arXiv:2502.18330.

## Dataset
- `data/j60.sm.tgz.gz` — 480 PSPLIB instances (48 groups × 10), each with 62 jobs, 4 renewable resources
- `data/j60hrs.sm` — best known makespans (upper bounds)

## Quick Start

```powershell
# Solve one instance
python scripts/solve_instance.py --input j6010_1.sm --output outputs/j6010_1.csv `
    --seed 42 --time-limit 300

# Run all 480 instances (4 parallel workers, 300s/instance)
python scripts/run_batch.py --output-dir outputs/ --workers 4 --time-limit 300

# Evaluate and find improvements
python scripts/evaluator.py --outputs outputs/
```

> 📘 **Pour un guide complet en français** (pipeline, affichage des résultats, interprétation), voir [`docs/GUIDE.md`](docs/GUIDE.md).

## Algorithm: GANS (Goncharov 2025)

| Component | Description |
|---|---|
| **Representation** | Activity list (topologically-valid permutation) |
| **Schedule decoder** | Serial SGS (earliest-start resource-feasible) |
| **Resource ranking** | Cumulative relaxation — scarcer = higher weight `w_k` |
| **Dense genes** | Time intervals where weighted unused resources < threshold R |
| **Crossover A** | Merge dense genes from dual parents (greedily dense-first) |
| **Crossover B** | Block-based with outgoing network preservation |
| **Mutation** | `n_swaps` random swaps + `n_relocations` relocations |
| **Neighborhood Search** | Block rescheduling with Tabu list (`TS = Σ s_j`) |
| **Population** | Size 60, initialized with 5 priority rules + random |

## Output Format

```
task_id,start_time
1,0
2,3
...
62,85
makespan,85
```

## Project Structure

```
competition/
├── data/                          # Input data
│   ├── j60.sm.tgz.gz             #   480 PSPLIB instances
│   └── j60hrs.sm                 #   Best known solutions
├── docs/                          # Documentation
│   ├── GUIDE.md                  #   Full guide (FR)
│   ├── article1.pdf              #   Reference article
│   └── S3C1447_Defi1VF.pdf      #   Competition subject
├── src/                           # Core algorithm source
│   ├── parser.py                 #   PSPLIB .sm parser
│   ├── sgs.py                    #   Serial SGS decoder
│   ├── utils.py                  #   Priority rules, helpers
│   └── gans.py                   #   GANS metaheuristic
├── scripts/                       # CLI scripts
│   ├── solve_instance.py         #   Single instance solver
│   ├── run_batch.py              #   Batch runner
│   └── evaluator.py              #   Results evaluator
├── outputs/                       # CSV results
├── README.md
└── requirements.txt
```

## Results

The GANS algorithm was tested on j60 instances with 20–300s per instance.
- **Easy groups (1–12)**: Regular improvements below or near reference UB
- **Hard groups (13, 25, 29, 41, 45)**: Reference UB from 2001–2008 authors — competitive within 5–25%

## References

- Goncharov, E. N. (2025). "A Hybrid Algorithm for the Resource-Constrained Project Scheduling Problem." arXiv:2502.18330
- Kolisch, R., Sprecher, A. (1996). PSPLIB – a Project Scheduling Problem Library. EJOR 96, 205–216.
