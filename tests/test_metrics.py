from types import SimpleNamespace
import pytest
from core.models import Job, Node, State, inventory
from metrics.compute import compute, change, DIRECTION
from sim.engine import Simulator

def test_all_metrics_hand_calculation():
    nodes = [Node("n", "a", 1, 16)]
    jobs = [Job("A", 0, 10, 1, 4, {"a": 1}), Job("B", 0, 10, 1, 4, {"a": 1})]
    run = Simulator(nodes, jobs, "fifo", round_seconds=10, w_max=5).run()
    m = compute(run)
    expected = dict(avg_completion=15, p99_completion=19.9, avg_wait=5, p99_wait=9.9,
        max_wait=10, starved=1, makespan=20, throughput=.1, utilisation=1,
        finish_fairness=2, oom_failures=0, preemptions=0, checkpoint_overhead=0,
        admission_queue_time=0, completed=2, unfinished=0, queue_length=0)
    for key, value in expected.items():
        assert m[key] == pytest.approx(value), key
    assert m["decision_seconds"] >= 0  # Wall-clock measurement
    assert set(DIRECTION) <= set(m)

def test_admission_wait_is_separate():
    jobs = [Job("A", 0, 20, 1, 4, {"a": 1}), Job("B", 0, 10, 1, 4, {"a": 1})]
    run = Simulator([Node("n", "a", 1, 16)], jobs, "fifo", round_seconds=10, max_active=1).run()
    assert compute(run)["admission_queue_time"] == 10
    assert compute(run)["max_wait"] == 0

def test_checkpoint_cost_and_oom_ablation():
    jobs = [Job("A", 0, 50, 1, 4, {"a": 1}), Job("B", 10, 10, 1, 4, {"a": 1})]
    run = Simulator([Node("n", "a", 1, 16)], jobs, "fifo",
                    round_seconds=10, checkpoint_seconds=2)
    run.step(); run.switch("srtf"); run.run()
    assert compute(run)["preemptions"] >= 1
    assert compute(run)["checkpoint_overhead"] >= 2
    nodes = [Node("a", "a", 1, 8), Node("b", "b", 1, 32)]
    j = Job("J", 10, 10, 1, 20, {"a": 10, "b": 1})
    unsafe = Simulator(nodes, [j], "fifo", round_seconds=10, memory_filter=False).run()
    assert compute(unsafe)["oom_failures"] == 1
    assert compute(unsafe)["completed"] == 0

@pytest.mark.parametrize("a,b,d,verdict", [(1,2,"lower","better"),(2,1,"lower","worse"),
    (2,1,"higher","better"),(1,2,"higher","worse"),(1,1,"lower","same")])
def test_change_direction(a,b,d,verdict):
    assert change(a,b,d)["verdict"] == verdict
