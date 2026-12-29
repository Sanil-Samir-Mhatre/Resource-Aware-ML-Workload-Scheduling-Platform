"""Linear programs for target time shares and deficit-based rounds."""
import numpy as np
from scipy.optimize import linprog
from core.policies.base import arrival_key, place

def solve_lp(cost, rows, limits, bounds):
    """Prefer CVXPY/HiGHS when installed, otherwise use SciPy's HiGHS."""
    try:
        import cvxpy as cp
    except ImportError:
        return linprog(cost, A_ub=rows, b_ub=limits, bounds=bounds, method="highs")
    if "HIGHS" not in cp.installed_solvers():
        return linprog(cost, A_ub=rows, b_ub=limits, bounds=bounds, method="highs")
    from types import SimpleNamespace
    x = cp.Variable(len(cost))
    constraints = [np.asarray(rows) @ x <= np.asarray(limits)]
    for i, (lo, hi) in enumerate(bounds):
        if lo is not None: constraints.append(x[i] >= lo)
        if hi is not None: constraints.append(x[i] <= hi)
    problem = cp.Problem(cp.Minimize(cost @ x), constraints)
    problem.solve(solver="HIGHS")
    return SimpleNamespace(success=problem.status == cp.OPTIMAL, x=x.value,
                           message=problem.status)

def target_shares(jobs, gpus, objective):
    types = sorted({g.gpu_type for g in gpus})
    if not jobs or not gpus:
        return {}
    n, k = len(jobs), len(types)
    counts = [sum(g.gpu_type == t for g in gpus) for t in types]
    memory = [min(g.memory for g in gpus if g.gpu_type == t) for t in types]
    rates = np.array([[s.job.rate(t, mem) if any(g.gpu_type == t and g.node == node and
                       sum(h.node == node for h in gpus) >= s.job.gpus
                       for node in {h.node for h in gpus} for g in gpus) else 0
                       for t, mem in zip(types, memory)] for s in jobs], dtype=float)
    # Equal-share reference uses a proportional split of feasible GPU capacity.
    normal = []
    for i, s in enumerate(jobs):
        weights = np.array([counts[j] if rates[i, j] > 0 else 0 for j in range(k)])
        if not weights.sum():
            normal.append(1.0)
        else:
            fraction = min(1.0, weights.sum() / (n * s.job.gpus))
            normal.append(float(rates[i] @ (weights / weights.sum()) * fraction))
    norm = rates / np.array(normal)[:, None]
    size = n * k
    fair = objective == "fairness"
    width = size + int(fair)
    rows, limits = [], []
    for i in range(n):
        row = np.zeros(width)
        row[i*k:(i+1)*k] = 1
        rows.append(row); limits.append(1)
    for j in range(k):
        row = np.zeros(width)
        for i, s in enumerate(jobs):
            row[i*k+j] = s.job.gpus
        rows.append(row); limits.append(counts[j])
    if fair:
        for i, s in enumerate(jobs):
            row = np.zeros(width)
            row[i*k:(i+1)*k] = -norm[i] * s.job.gpus
            row[-1] = 1
            rows.append(row); limits.append(0)
    bounds = [(0, 1 if r > 0 else 0) for r in rates.flat] + ([(0, None)] if fair else [])
    cost = np.zeros(width)
    if fair:
        cost[-1] = -1
    else:
        cost[:] = -norm.flatten()
    result = solve_lp(cost, rows, limits, bounds)
    if not result.success:
        raise RuntimeError(result.message)
    if fair:
        # Among max-min solutions, maximise throughput without reducing the minimum.
        bounds[-1] = (max(0, result.x[-1] - 1e-9), None)
        cost[:size] = -norm.flatten()
        cost[-1] = 0
        result = solve_lp(cost, rows, limits, bounds)
        if not result.success:
            raise RuntimeError(result.message)
    shares = result.x[:size].reshape(n, k)
    return {(s.job.id, t): max(0.0, float(shares[i, j]))
            for i, s in enumerate(jobs) for j, t in enumerate(types)}

class SharePolicy:
    def __init__(self, objective="efficiency", w_max=None):
        if objective not in ("efficiency", "fairness") or (w_max is not None and w_max < 0):
            raise ValueError("Invalid share policy")
        self.objective, self.w_max = objective, w_max
        self._share_key = None
        self._shares = {}

    def shares_for(self, jobs, gpus):
        # Targets depend on job profiles and inventory, not elapsed progress.
        key = (self.objective, tuple((s.job.id, s.job.gpus, s.job.memory,
               tuple(sorted(s.job.throughput.items()))) for s in jobs), tuple(gpus))
        if key != self._share_key:
            self._shares = target_shares(jobs, gpus, self.objective)
            self._share_key = key
        return self._shares

    def schedule(self, jobs, gpus, now):
        jobs = sorted(jobs, key=arrival_key)
        shares = self.shares_for(jobs, gpus)
        free, result = set(gpus), {}
        urgent = []
        for s in jobs:
            if self.w_max is not None and s.waited(now) >= self.w_max:
                origin = s.last_end if s.last_end is not None else s.admitted
                if s.urgent_since is None:
                    s.urgent_since = (origin if origin is not None else now) + self.w_max
                urgent.append(s)
        for s in sorted(urgent, key=lambda s: (s.urgent_since, arrival_key(s))):
            allocation = place(s, free)
            if allocation:
                result[s.job.id] = allocation
        pairs = []
        for s in jobs:
            elapsed = max(1.0, now - (s.admitted if s.admitted is not None else now))
            for t in sorted({g.gpu_type for g in gpus}):
                target = shares.get((s.job.id, t), 0)
                received = s.received.get(t, 0) / elapsed
                if target > 1e-8:
                    ratio = float("inf") if received == 0 else target / received
                    pairs.append((-ratio, arrival_key(s), -target, t, s))
        for _, _, _, t, s in sorted(pairs, key=lambda p: p[:4]):
            if s.job.id in result:
                continue
            typed = {g for g in free if g.gpu_type == t}
            allocation = place(s, typed)
            if allocation:
                result[s.job.id] = allocation
                free.difference_update(allocation)
        # Backfill otherwise unused GPUs, including zero-share jobs.
        for s in jobs:
            if s.job.id not in result:
                allocation = place(s, free)
                if allocation:
                    result[s.job.id] = allocation
        return result
