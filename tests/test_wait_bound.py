"""Original single-GPU waiting bound, tested without relaxing its limit."""
import math
import random
import pytest
from core.models import Job, Node
from sim.engine import Simulator

@pytest.mark.parametrize("seed", range(1000))
def test_single_gpu_gap_bound(seed):
    rng = random.Random(seed)
    count = rng.randint(1, 4)
    nodes = [Node("n", "a", count, 16)]
    n = rng.randint(2, 8)
    r = 10
    w = rng.choice([5, 10, 20, 30])
    jobs = [Job(f"j{i}", rng.randrange(0, 5)*r, rng.randint(1, 5)*r, 1, 4, {"a": 1})
            for i in range(n)]
    run = Simulator(nodes, jobs, "waitguard", round_seconds=r, w_max=w,
                    max_active=n).run(200)
    assert run.done
    bound = w + math.ceil(n / count) * r
    for j in jobs:
        intervals = [e for e in run.events if e["job"] == j.id and e["state"] == "running"]
        origin = run.states[j.id].admitted
        for e in intervals:
            assert e["start"] - origin <= bound, (seed, j.id, bound, e, origin)
            origin = e["end"]

@pytest.mark.parametrize("seed", range(250))
def test_heterogeneous_single_gpu_gap_bound(seed):
    rng = random.Random(10000 + seed)
    nodes = [Node("a", "a", rng.randint(1, 3), 16),
             Node("b", "b", rng.randint(1, 3), 40)]
    n, r, w = rng.randint(2, 8), 10, rng.choice([5, 10, 20, 30])
    jobs = [Job(f"j{i}", rng.randrange(5)*r, rng.randint(1, 5)*r, 1,
                rng.choice([4, 20]), {"a": rng.randint(1, 5), "b": rng.randint(1, 5)})
            for i in range(n)]
    run = Simulator(nodes, jobs, "waitguard", round_seconds=r, w_max=w, max_active=n).run(200)
    assert run.done
    for j in jobs:
        feasible = sum(j.rate(node.gpu_type, node.memory) > 0 for node in nodes
                       for _ in range(node.count))
        bound = w + math.ceil(n / feasible) * r
        origin = run.states[j.id].admitted
        for e in run.events:
            if e["job"] == j.id and e["state"] == "running":
                assert e["start"] - origin <= bound, (seed, j.id, bound, e, origin)
                origin = e["end"]
