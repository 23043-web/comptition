# 📘 Guide Complet — Solveur RCPSP (GANS)

## 1. Qu'est-ce que le RCPSP ?

Le **RCPSP** (Resource-Constrained Project Scheduling Problem) est un problème d'ordonnancement classique :

- On a **N activités** (tâches) à planifier, chacune avec une **durée** et des **besoins en ressources**.
- Il y a des **contraintes de précédence** : certaines tâches doivent finir avant que d'autres ne commencent.
- Il y a **K ressources renouvelables** avec des **capacités limitées** (ex. : machines, ouvriers).
- **Objectif** : minimiser le **makespan** (durée totale du projet).

### Le Dataset j60

Le jeu de données utilisé est **PSPLIB j60** :
- **480 instances** (48 groupes × 10 instances)
- Chaque instance : **62 tâches** (dont source et puits), **4 ressources**
- Format de fichier : `.sm` (Patterson/PSPLIB standard)
- Fichier de référence `j60hrs.sm` : meilleures solutions connues (upper bounds)

---

## 2. L'algorithme GANS

**GANS** = Genetic Algorithm with Neighborhood Search (Goncharov, 2025).

C'est un algorithme hybride qui combine un **algorithme génétique** avec une **recherche de voisinage** de type Tabu.

### Pipeline de résolution

```
┌─────────────────────────────────────────────────────────────────────┐
│                        PIPELINE GANS                                │
│                                                                     │
│  1. LECTURE        Parser .sm → RCPSPInstance (parser.py)           │
│  2. INITIALISATION Population de 60 individus (5 règles + random)  │
│  3. ÉVALUATION     Serial SGS → makespan (sgs.py)                  │
│  4. SÉLECTION      Tournoi (k=5)                                   │
│  5. CROISEMENT     Crossover A (dense genes) ou B (block)          │
│  6. MUTATION       Swaps + Relocations (utils.py)                  │
│  7. VOISINAGE      Neighborhood Search Tabu (gans.py)              │
│  8. RÉPÉTER        Jusqu'à time_limit                              │
│  9. SORTIE         CSV : task_id, start_time + makespan            │
└─────────────────────────────────────────────────────────────────────┘
```

### Composants clés

| Fichier | Rôle |
|---------|------|
| `src/parser.py` | Parse les fichiers `.sm` PSPLIB en objets `RCPSPInstance` |
| `src/sgs.py` | Décodeur Serial SGS — transforme une liste d'activités en schedule |
| `src/utils.py` | Règles de priorité (SPT, LPT, LFT, MTS, etc.) + opérateurs de mutation |
| `src/gans.py` | Cœur de l'algorithme : crossover, neighborhood search, `GANSSolver` |
| `scripts/solve_instance.py` | Point d'entrée CLI pour résoudre une seule instance |
| `scripts/run_batch.py` | Lance le solveur sur les 480 instances en parallèle |
| `scripts/evaluator.py` | Compare les résultats aux meilleures solutions connues |

---

## 3. Structure du projet

```
competition/
├── data/                          # Données d'entrée
│   ├── j60.sm.tgz.gz             #   Archive des 480 instances
│   └── j60hrs.sm                 #   Meilleures solutions connues
├── docs/                          # Documentation
│   ├── GUIDE.md                  #   Ce fichier
│   ├── article1.pdf              #   Article Goncharov (2025)
│   └── S3C1447_Defi1VF.pdf      #   Sujet du défi
├── src/                           # Code source (algorithme)
│   ├── __init__.py
│   ├── parser.py                 #   Parseur PSPLIB
│   ├── sgs.py                    #   Schedule Generation Scheme
│   ├── utils.py                  #   Règles de priorité + helpers
│   └── gans.py                   #   Algorithme GANS
├── scripts/                       # Scripts exécutables
│   ├── solve_instance.py         #   Résoudre 1 instance
│   ├── run_batch.py              #   Batch (480 instances)
│   └── evaluator.py              #   Évaluer les résultats
├── outputs/                       # Résultats CSV
├── README.md
└── requirements.txt
```

---

## 4. Comment lancer le solveur

> **Prérequis** : Python 3.10+ — aucune dépendance externe requise pour GANS (pur Python).

Toutes les commandes s'exécutent **depuis la racine du projet** (`competition/`).

### 4.1 Résoudre une seule instance

```powershell
python scripts/solve_instance.py --input j6010_1.sm --archive data/j60.sm.tgz.gz `
    --output outputs/j6010_1.csv --seed 42 --time-limit 300
```

**Paramètres :**
| Paramètre | Description | Défaut |
|-----------|-------------|--------|
| `--input` | Nom du fichier `.sm` (dans l'archive) | *requis* |
| `--archive` | Chemin vers l'archive `.tgz.gz` | `data/j60.sm.tgz.gz` |
| `--output` | Fichier CSV de sortie | `outputs/<nom>.csv` |
| `--seed` | Graine aléatoire | `42` |
| `--time-limit` | Temps max en secondes | `300` |
| `--method` | `gans` ou `greedy` | `gans` |

### 4.2 Lancer le batch complet (480 instances)

```powershell
python scripts/run_batch.py --archive data/j60.sm.tgz.gz --ref data/j60hrs.sm `
    --output-dir outputs/ --workers 4 --time-limit 300
```

**Paramètres supplémentaires :**
| Paramètre | Description | Défaut |
|-----------|-------------|--------|
| `--workers` | Nombre de workers parallèles | `4` |
| `--limit` | Limiter le nombre d'instances (pour test) | Toutes |

### 4.3 Mode rapide (greedy, pour tester)

```powershell
# Résoudre une instance avec le mode greedy (très rapide, ~1s)
python scripts/solve_instance.py --input j6010_1.sm --method greedy

# Batch greedy sur 10 instances seulement
python scripts/run_batch.py --method greedy --limit 10 --workers 1
```

---

## 5. Comment afficher les résultats

### 5.1 Lancer l'évaluateur

```powershell
python scripts/evaluator.py --ref data/j60hrs.sm --outputs outputs/
```

**C'est la commande principale pour voir les résultats.** Elle affiche un tableau comparatif dans le terminal :

```
==========================================================================================
INSTANCE               SOLVER  REFERENCE     GAP%   IMPROVED
==========================================================================================
j6010_1                    83         85   -2.35% *** IMPROVED ***
j6010_2                    72         72   +0.00%
j6010_3                    81         78   +3.85%
...
==========================================================================================
Total evaluated: 480
Improved over reference: 12
Average gap vs reference: +4.52%
```

### 5.2 Voir uniquement les améliorations

```powershell
python scripts/evaluator.py --ref data/j60hrs.sm --outputs outputs/ --open-only
```

Ceci n'affiche **que les instances où notre solveur bat la référence**.

### 5.3 Fichiers de sortie générés

Après l'évaluation, trois fichiers sont créés dans `outputs/` :

| Fichier | Contenu |
|---------|---------|
| `outputs/summary.csv` | Tableau complet avec toutes les instances évaluées |
| `outputs/improvements.csv` | Tableau au format compétition (seulement les améliorations) |
| `outputs/batch_log.csv` | Log du batch avec les temps d'exécution |

### 5.4 Format d'un fichier résultat (CSV)

Chaque fichier `outputs/j60XX_Y.csv` contient :

```csv
task_id,start_time
1,0
2,3
3,5
...
62,85
makespan,85
```

- **task_id** : numéro de la tâche (1-indexé)
- **start_time** : temps de début calculé par le solveur
- **makespan** : dernière ligne = durée totale du projet (objectif à minimiser)

### 5.5 Consulter un résultat individuel

Pour voir le résultat d'une instance spécifique :

```powershell
# Afficher le contenu du CSV
Get-Content outputs/j6010_1.csv

# Ou juste le makespan
Select-String "makespan" outputs/j6010_1.csv
```

---

## 6. Interpréter les résultats

- **Gap% négatif** (ex: `-2.35%`) → ✅ Notre solveur a **amélioré** la solution de référence !
- **Gap% = 0%** → On a trouvé la même solution que la référence.
- **Gap% positif** (ex: `+5.00%`) → Notre solution est 5% moins bonne que la référence.
- **`*** IMPROVED ***`** → Cette instance est candidate pour soumission à la compétition.

### Comment soumettre

Le fichier `outputs/improvements.csv` contient directement le tableau au format demandé par la compétition :

```
Instance, Type Solution, Valeur, Technique, Temps, Machine, Ancienne Valeur
j6010_1, HEUR, 83, GANS (Goncharov 2025), -, Python 3.13 Windows 10, 85
```

---

## 7. Résumé rapide des commandes

```powershell
# 1. Résoudre toutes les instances (long ≈ 480 × time_limit / workers)
python scripts/run_batch.py

# 2. Afficher les résultats
python scripts/evaluator.py

# 3. Voir seulement les améliorations
python scripts/evaluator.py --open-only
```
