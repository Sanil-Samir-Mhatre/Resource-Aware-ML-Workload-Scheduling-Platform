import random
import pytest
from core.models import Job, Node, State, inventory
from core.policies import make_policy
from core.policies.shares import target_shares
from sim.engine import Simulator
from sim.compare import Comparison
from sim.workloads import synthetic
from metrics.compute import compute, change, percentile

def job(name, length, arrival=0, rates=None, gpus=1, memory=4):
    return Job(name, arrival, length, gpus, memory, rates or {"a": 1})

def test_hand_worked_fifo():
    nodes = [Node("n", "a", 2, 16)]
    run = Simulator(nodes, [job("A", 10), job("B", 20), job("C", 10)],
                    "fifo", round_seconds=10).run()
    assert {k: s.finish for k,s in run.states.items()} == {"A": 10, "B": 20, "C": 20}
    m = compute(run)
    assert m["avg_completion"] == pytest.approx(50/3)
    assert m["avg_wait"] == pytest.approx(10/3)
    assert m["max_wait"] == 10
    assert m["makespan"] == 20
    assert m["utilisation"] == 1
    assert m["throughput"] == pytest.approx(3/20)
    assert m["p99_completion"] == pytest.approx(20)
    assert m["admission_queue_time"] == 0
    assert m["finish_fairness"] == 2
    assert m["preemptions"] == 0

@pytest.mark.parametrize("name", ["fifo", "kubernetes", "srtf", "las", "fairness", "efficiency", "waitguard"])
def test_policies_feasible_and_deterministic(name):
    nodes = [Node("a", "a", 1, 16), Node("b", "b", 1, 8)]
    jobs = [job("A", 30, rates={"a": 4, "b": 1}), job("B", 10, rates={"a": 1, "b": 2}),
            job("C", 8, rates={"a": 2, "b": 1}, memory=12)]
    a = Simulator(nodes, jobs, name, round_seconds=2, w_max=4).run()
    b = Simulator(nodes, jobs, name, round_seconds=2, w_max=4).run()
    assert a.done and b.done
    assert a.events == b.events
    assert a.decisions == b.decisions
    for d in a.decisions:
        assigned = [g for group in d["placements"].values() for g in group]
        assert len(assigned) == len(set(assigned))
        if name != "kubernetes":
            assert not any(g.startswith("b/") for g in d["placements"].get("C", []))

def test_ordered_baselines_hand_worked():
    nodes = [Node("slow", "b", 1, 16), Node("fast", "a", 1, 16)]
    gpu = inventory(nodes)
    states = [State(job("A", 20, rates={"a": 4, "b": 1}), 20, admitted=0),
              State(job("B", 2, rates={"a": 2, "b": 1}), 2, admitted=0)]
    assert make_policy("fifo").schedule(states, gpu, 0)["A"][0].gpu_type == "a"
    assert make_policy("kubernetes").schedule(states, gpu, 0)["A"][0].gpu_type == "b"
    one = (gpu[1],)
    assert list(make_policy("srtf").schedule(states, one, 0)) == ["B"]
    states[0].received = {"a": 5}
    assert list(make_policy("las").schedule(states, one, 0)) == ["B"]

def test_homogeneous_fair_split():
    g = inventory([Node("n", "a", 1, 16)])
    states = [State(job("A", 10), 10), State(job("B", 10), 10)]
    shares = target_shares(states, g, "fairness")
    assert shares["A", "a"] == pytest.approx(.5, abs=1e-7)
    assert shares["B", "a"] == pytest.approx(.5, abs=1e-7)

def test_kubernetes_first_node_ignores_model_memory_and_speed():
    nodes = [Node("small", "slow", 1, 8), Node("large", "fast", 1, 32)]
    jobs = [Job("A", 0, 10, 1, 20, {"slow": 1, "fast": 10})]
    kube = Simulator(nodes, jobs, "kubernetes", round_seconds=10).run()
    fifo = Simulator(nodes, jobs, "fifo", round_seconds=10).run()
    assert compute(kube)["oom_failures"] == 1
    assert compute(kube)["completed"] == 0
    assert compute(fifo)["completed"] == 1
    assert fifo.events[0]["gpu_type"] == "fast"

def test_guard_serves_zero_share_job():
    nodes = [Node("fast", "a", 1, 16), Node("slow", "b", 1, 16)]
    jobs = [job("A", 1000, rates={"a": 10, "b": 1}),
            job("B", 1000, rates={"a": 1, "b": 10}),
            job("C", 1000, rates={"a": 1, "b": 1})]
    no = Simulator(nodes, jobs, "efficiency", round_seconds=10).run(8)
    yes = Simulator(nodes, jobs, "waitguard", round_seconds=10, w_max=20).run(8)
    assert not no.states["C"].received
    assert yes.states["C"].received

def test_same_scheduler_zero_simulated_differences():
    from metrics.compute import DIRECTION
    comparison = Comparison([Node("n", "a", 1, 16)], [job("A", 10), job("B", 20)],
                            ["fifo", "fifo"], round_seconds=5).run()
    a,b = [compute(r) for r in comparison.runs]
    for k in DIRECTION:
        if k != "decision_seconds":
            assert a[k] == b[k], k

def test_switch_preserves_progress_and_checkpoint():
    s = Simulator([Node("n", "a", 1, 16)], [job("A", 30), job("B", 10)],
                  "fifo", round_seconds=10, checkpoint_seconds=2)
    s.step()
    assert s.states["A"].remaining == 20
    s.switch("srtf")
    s.run()
    assert s.done
    assert s.states["A"].remaining == 0
    assert s.preemptions >= 1
    assert s.checkpoint_time >= 2
    assert s.switches[0]["time"] == 10
    assert sum((e["end"]-e["start"]) for e in s.events if e["state"] == "running") == 40

def test_metric_helpers_and_unfinished():
    assert percentile([1, 2, 3, 4], .99) == pytest.approx(3.97)
    assert change(8, 10, "lower") == dict(value=-20, unit="%", verdict="better", direction="lower")
    assert change(2, 0, "lower")["unit"] == "difference"
    s = Simulator([Node("n", "a", 1, 16)], [job("A", 100), job("B", 100)],
                  "fifo", round_seconds=10, w_max=5)
    s.step()
    m = compute(s)
    assert m["unfinished"] == 2 and m["completed"] == 0
    assert m["max_wait"] == 10 and m["starved"] == 1

def test_seeded_workload():
    assert synthetic(123) == synthetic(123)
    assert synthetic(123) != synthetic(124)

def test_shared_clock_after_one_cluster_finishes():
    nodes = [Node("n", "a", 1, 16)]
    comp = Comparison(nodes, [job("A", 10)], ["fifo", "waitguard"], round_seconds=10)
    comp.step()
    comp.step()
    assert comp.now == 20
    assert [r.now for r in comp.runs] == [20, 20]
    for r in comp.runs:
        r.add(job("B", 10, arrival=comp.now))
    comp.run()
    assert [r.states["B"].finish for r in comp.runs] == [30, 30]
