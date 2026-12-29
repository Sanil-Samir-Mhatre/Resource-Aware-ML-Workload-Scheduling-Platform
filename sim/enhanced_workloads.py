"""Fixed experimental workloads for evaluating WaitGuard+."""
from dataclasses import replace
from core.models import Job, Node
from sim.workloads import default_nodes, starvation_workload, synthetic

SCENARIOS = {
    "starvation": {"title": "1 · A job gets left behind", "w_rounds": 10, "cost": 0,
        "watch": "Choose job C. Watch how the waiting rule lets it run earlier.",
        "description": "Four GPU specialists compete with a fifth job. Same inputs as the original comparison page."},
    "tight": {"title": "2 · A tighter waiting limit", "w_rounds": 2, "cost": 0,
        "watch": "Choose job C. The shorter limit makes it urgent sooner.",
        "description": "The same five jobs, with a two-round waiting limit."},
    "normal": {"title": "3 · Normal workload", "w_rounds": 10, "cost": 0,
        "watch": "Look for whether the GPU blocks change at all. Similar results are useful too.",
        "description": "Twenty jobs generated with seed 0 and an arrival rate of 0.15 jobs per second."},
    "tradeoff": {"title": "4 · Waiting vs completion", "w_rounds": 5, "cost": 0,
        "watch": "Compare the longest wait with average completion time. They can move in opposite directions.",
        "description": "Twenty jobs generated with seed 7, testing the waiting and completion tradeoff."},
}

STRESS_SCENARIOS = {
    "churn": {"title": "Stress test · Checkpoint interruptions", "w_rounds": 5, "cost": 12,
        "watch": "Look for amber checkpoint periods and compare the interruption counts.",
        "description": "Twenty mixed jobs arrive over time. Moving a job costs 12 seconds."},
    "packing": {"title": "Stress test · Multi-GPU packing", "w_rounds": 4, "cost": 5,
        "watch": "Choose large-4. Orange GPU blocks are held for a job that needs several slots.",
        "description": "Small jobs compete with a four-GPU job on a node that can hold all four."},
    "mixed": {"title": "Stress test · Mixed cluster pressure", "w_rounds": 5, "cost": 8,
        "watch": "Compare all three lanes. The extra rules can make completion slower.",
        "description": "A busy arrival stream mixes one-GPU and multi-GPU jobs across different nodes."},
}
ALL_SCENARIOS = {**SCENARIOS, **STRESS_SCENARIOS}
QUICK_LIMITS = {"starvation": 3, "tight": 1}


def demo_workload(key, quick=True):
    """Short teaching inputs for the two long examples, or the original inputs."""
    nodes, jobs = workload(key)
    if quick and key in QUICK_LIMITS:
        jobs = [replace(j, iterations=300 if j.id == "C" else 3000) for j in jobs]
    return nodes, jobs

def workload(key):
    if key == "starvation":
        return default_nodes(), starvation_workload()
    if key == "tight":
        return default_nodes(), starvation_workload()
    if key in ("normal", "tradeoff"):
        return default_nodes(), synthetic(0 if key == "normal" else 7, 20, .15)
    if key == "churn":
        return default_nodes(), synthetic(7, 20, .15)
    nodes = [Node("fast-big", "fast", 4, 40), Node("fast-small", "fast", 2, 40),
             Node("slow", "slow", 2, 16)]
    if key == "packing":
        jobs = [Job(f"small-{i}", 0, 3000 + i * 500, 1, 8, {"fast": 20, "slow": 10})
                for i in range(6)]
        jobs.append(Job("large-4", 30, 18000, 4, 12, {"fast": 65, "slow": 30}))
        return nodes, jobs
    if key == "mixed":
        jobs = synthetic(12, 30, .3)
        jobs.extend([Job("large-2", 45, 5000, 2, 12, {"fast": 35, "slow": 18}),
                     Job("large-4", 75, 12000, 4, 20, {"fast": 60, "slow": 0})])
        return nodes, jobs
    raise ValueError(key)
