from core.models import Job, Node, State, inventory
from core.policies.enhanced import EnhancedPolicy
from sim.engine import Simulator


def make_state(name, count=1, admitted=0):
    job = Job(name, 0, 100, count, 4, {"a": 10})
    return State(job, job.iterations, admitted=admitted)


def test_packing_preserves_larger_node():
    gpus = inventory([Node("large", "a", 4, 16), Node("small", "a", 2, 16)])
    policy = EnhancedPolicy(w_max=None)
    result = policy.schedule([make_state("A")], gpus, 0)
    assert result["A"][0].node == "small"


def test_retention_bonus_can_preserve_running_job(monkeypatch):
    gpus = inventory([Node("n", "a", 1, 16)])
    a, b = make_state("A"), make_state("B")
    b.placement = gpus
    monkeypatch.setattr("core.policies.shares.target_shares",
                        lambda *args: {("A", "a"): .5, ("B", "a"): .5})
    policy = EnhancedPolicy(w_max=None)
    policy.checkpoint_seconds, policy.round_seconds = 6, 30
    assert list(policy.schedule([a, b], gpus, 10)) == ["B"]
    policy.retention = False
    assert list(policy.schedule([a, b], gpus, 10)) == ["A"]


def test_reservation_holds_partial_node_for_large_job():
    gpus = inventory([Node("n", "a", 2, 16)])
    urgent = make_state("A")
    large = make_state("B", count=2, admitted=50)
    small = make_state("C", admitted=90)
    policy = EnhancedPolicy(w_max=100)
    result = policy.schedule([urgent, large, small], gpus, 100)
    assert set(result) == {"A"}
    assert policy.last_reservations == [{"job": "B", "node": "n", "gpus": ["n/1"]}]
    policy.reservation = False
    assert set(policy.schedule([urgent, large, small], gpus, 100)) == {"A", "C"}


def test_enhanced_simulation_is_deterministic_and_feasible():
    nodes = [Node("n", "a", 2, 16)]
    jobs = [make_state("A", 2).job, make_state("B").job]
    kwargs = dict(policy="waitguard_plus", round_seconds=5, w_max=10, checkpoint_seconds=1)
    first, second = Simulator(nodes, jobs, **kwargs).run(), Simulator(nodes, jobs, **kwargs).run()
    assert first.done and second.done
    assert first.events == second.events
    assert first.decisions == second.decisions
    for decision in first.decisions:
        slots = [gpu for group in decision["placements"].values() for gpu in group]
        assert len(slots) == len(set(slots))
