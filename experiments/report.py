"""Run independent seeded comparisons and report mean and sample spread."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from sim.compare import Comparison
from sim.workloads import default_nodes, synthetic
from metrics.compute import compute, DIRECTION
from metrics.storage import Store

def report(seeds, policies, output, w_max=300, objective="efficiency",
           nodes=None, count=30, arrival_rate=.15, round_seconds=30,
           max_active=100, checkpoint_seconds=0, large=False, source="synthetic", assumed_memory=8,
           owner="local"):
    if len(seeds) < 10:
        raise ValueError("A report requires at least ten seeds")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    store = Store(output / "runs.sqlite")
    records = []
    for seed in seeds:
        cluster = nodes or default_nodes()
        if source == "gavel":
            from profiler.published import gavel_workload
            jobs = gavel_workload(seed, count, arrival_rate, assumed_memory)
        else:
            jobs = synthetic(seed, count=count, arrival_rate=arrival_rate, large=large)
        comparison = Comparison(cluster, jobs, policies, w_max=w_max, objective=objective,
            round_seconds=round_seconds, max_active=max_active, checkpoint_seconds=checkpoint_seconds).run()
        for name, run in zip(policies, comparison.runs):
            if not run.done:
                raise RuntimeError(f"{name} did not finish for seed {seed}")
            metrics = compute(run)
            store.save(run, seed, {"w_max": w_max, "objective": objective, "nodes": [vars(n) for n in cluster],
                "jobs": [vars(j) for j in jobs], "round_seconds": round_seconds,
                "max_active": max_active, "checkpoint_seconds": checkpoint_seconds, "owner": owner,
                "source": source})
            records.append({"seed": seed, "scheduler": name, **metrics})
    with (output / "seeds.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    rows = []
    for name in policies:
        for key in DIRECTION:
            values = [r[key] for r in records if r["scheduler"] == name]
            rows.append(dict(scheduler=name, metric=key, mean=mean(values), sample_sd=stdev(values)))
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    return rows

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="results/report")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--policies", nargs="+", default=["efficiency", "waitguard"])
    p.add_argument("--w-max", type=float, default=300)
    p.add_argument("--objective", choices=["efficiency", "fairness"], default="efficiency")
    a = p.parse_args()
    report(list(range(a.seeds)), a.policies, a.output, a.w_max, a.objective)
    print(f"Report written to {a.output}")

if __name__ == "__main__":
    main()
