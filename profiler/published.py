"""Read solo-job rates from Gavel's published physical-cluster table."""
import ast
import json
import random
from pathlib import Path
from core.models import Job, Node

TABLE = Path(__file__).resolve().parents[1] / "data" / "gavel" / "physical_cluster_throughputs.json"

def solo_rates(path=TABLE):
    table = json.loads(Path(path).read_text(encoding="utf-8"))
    models = {}
    for gpu in ("k80", "p100", "v100"):
        for key, values in table[gpu].items():
            model, count = ast.literal_eval(key)
            rate = values.get("null")
            if count == 1 and isinstance(rate, (float, int)) and rate > 0:
                models.setdefault(model, {})[gpu] = float(rate)
    return {model: rates for model, rates in models.items() if len(rates) == 3}

def gavel_nodes():
    # Example capacities for the simulator. Replace with actual node capacities.
    return [Node("k80-0", "k80", 1, 12), Node("p100-0", "p100", 1, 16),
            Node("v100-0", "v100", 1, 16)]

def gavel_workload(seed, count, arrival_rate, assumed_memory):
    if count < 1 or arrival_rate <= 0 or assumed_memory <= 0:
        raise ValueError("Invalid Gavel workload configuration")
    rates = solo_rates()
    rng = random.Random(seed)
    now, jobs = 0.0, []
    for i in range(count):
        if i:
            now += rng.expovariate(arrival_rate)
        model = rng.choice(sorted(rates))
        # Duration and memory are synthetic inputs. Only throughput is published.
        iterations = rng.uniform(300, 1500)
        jobs.append(Job(f"{i:03}-{model}", now, iterations, 1, assumed_memory, rates[model]))
    return jobs
