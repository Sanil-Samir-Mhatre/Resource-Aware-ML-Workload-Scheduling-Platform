"""Reproducible synthetic workloads and user-supplied JSON/CSV traces."""
import csv
import json
import random
from core.models import Job, Node

def default_nodes():
    return [Node("fast-0", "fast", 2, 40), Node("slow-0", "slow", 2, 16)]

def synthetic(seed, count=20, arrival_rate=0.04, large=False):
    if count < 1 or arrival_rate <= 0:
        raise ValueError("Count and arrival rate must be positive")
    rng = random.Random(seed)
    now, jobs = 0.0, []
    for i in range(count):
        if i:
            now += rng.expovariate(arrival_rate)
        speed = rng.uniform(0.8, 1.2)
        kind = rng.choice(["fast-heavy", "balanced", "slow-friendly"])
        rates = {"fast-heavy": (40, 10), "balanced": (25, 20),
                 "slow-friendly": (14, 13)}[kind]
        jobs.append(Job(f"job-{i:03}", now, rng.uniform(300, 1500),
                        1, rng.choice([4, 8, 12, 20]),
                        {"fast": rates[0]*speed, "slow": rates[1]*speed}))
    if large:
        jobs.append(Job("large-job", now / 2, 8000, 2, 12, {"fast": 25, "slow": 12}))
    return jobs

def starvation_workload():
    """Illustrative long specialists leave a zero-share job waiting."""
    jobs = []
    for i in range(2):
        jobs.append(Job(f"A{i}", 0, 30000, 1, 4, {"fast": 10, "slow": 1}))
        jobs.append(Job(f"B{i}", 0, 30000, 1, 4, {"fast": 1, "slow": 10}))
    jobs.append(Job("C", 0, 30000, 1, 4, {"fast": 1, "slow": 1}))
    return jobs

def load_trace(path):
    # JSON is a list of Job dictionaries. CSV throughput is a JSON object.
    if str(path).lower().endswith(".csv"):
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        return [Job(r["id"], float(r["arrival"]), float(r["iterations"]),
                    int(r["gpus"]), float(r["memory"]), json.loads(r["throughput"])) for r in rows]
    with open(path, encoding="utf-8") as f:
        return [Job(**r) for r in json.load(f)]
