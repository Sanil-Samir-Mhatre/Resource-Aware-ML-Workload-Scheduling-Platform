"""Independent teaching illustration of Gavel's round mechanism.

This is not the Stanford implementation. See the OSDI 2020 paper, section 5.
The caller supplies feasible candidate combinations and policy target shares.
"""

def max_min_shares(throughput, capacity, scales, equal_rates, weights=None):
    """Illustrate the weighted max-min LP in Gavel section 4.1, without co-location.

    Rows are jobs and columns are GPU types. A zero rate means infeasible.
    This returns the first max-min solution, before optional water filling.
    """
    import numpy as np
    from scipy.optimize import linprog
    rates = np.asarray(throughput, dtype=float)
    n, k = rates.shape
    weights = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    rows, limits = [], []
    for i in range(n):
        row = np.zeros(n * k + 1)
        row[i*k:(i+1)*k] = 1
        rows.append(row); limits.append(1)
        fair = np.zeros(n * k + 1)
        fair[i*k:(i+1)*k] = -rates[i] * scales[i] / (equal_rates[i] * weights[i])
        fair[-1] = 1
        rows.append(fair); limits.append(0)
    for g in range(k):
        row = np.zeros(n * k + 1)
        for i in range(n):
            row[i*k+g] = scales[i]
        rows.append(row); limits.append(capacity[g])
    bounds = [(0, 1 if rate > 0 else 0) for rate in rates.flat] + [(0, None)]
    objective = np.zeros(n * k + 1)
    objective[-1] = -1
    result = linprog(objective, A_ub=rows, b_ub=limits, bounds=bounds, method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x[:-1].reshape(n, k)

def round_priorities(targets, seconds):
    """Keys are (combination_id, GPU_type). Seconds are measured per type."""
    priorities = {}
    for key, target in targets.items():
        if target <= 0:
            continue
        combination, gpu_type = key
        total = sum(value for (_, kind), value in seconds.items() if kind == gpu_type)
        received = seconds.get(key, 0) / total if total else 0
        priorities[key] = target / received if received else float("inf")
    return priorities

def schedule_round(targets, seconds, candidates, capacity):
    """Candidates map combination IDs to jobs, GPU type and GPU count."""
    priorities = round_priorities(targets, seconds)
    free = dict(capacity)
    used_jobs = set()
    selected = []
    for key in sorted(priorities, key=lambda k: (-priorities[k], k)):
        combination, gpu_type = key
        candidate = candidates[combination]
        jobs = set(candidate["jobs"])
        count = candidate["gpus"]
        if jobs & used_jobs or count > free.get(gpu_type, 0):
            continue
        selected.append((combination, gpu_type))
        used_jobs.update(jobs)
        free[gpu_type] -= count
    return selected
