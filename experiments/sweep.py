"""Reproduce waiting-limit sweeps under both base policies."""
import argparse
import csv
from pathlib import Path
from sim.engine import Simulator
from sim.workloads import default_nodes, synthetic
from metrics.compute import compute

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/sweep.csv")
    args = parser.parse_args()
    rows = []
    for seed in range(10):
        jobs = synthetic(seed, 30, .15, large=True)
        for objective in ("efficiency", "fairness"):
            for rounds in (5, 10, 20, 40, None):
                run = Simulator(default_nodes(), jobs, "waitguard", round_seconds=30,
                                w_max=None if rounds is None else rounds * 30,
                                objective=objective).run()
                rows.append(dict(seed=seed, objective=objective, w_max_rounds=rounds,
                                 memory_filter=True, **compute(run)))
            run = Simulator(default_nodes(), jobs, "waitguard", round_seconds=30,
                            w_max=300, objective=objective, memory_filter=False).run()
            rows.append(dict(seed=seed, objective=objective, w_max_rounds=10,
                             memory_filter=False, **compute(run)))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    from experiments.plots import sweep_plot
    sweep_plot(rows, path.with_suffix(".svg"))

if __name__ == "__main__":
    main()
