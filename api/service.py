"""Local comparison service. One shared session per process."""
import asyncio
from dataclasses import asdict
from core.models import Job, Node
from core.policies import LABELS
from sim.compare import Comparison
from sim.workloads import default_nodes, synthetic
from metrics.storage import Store
from metrics.compute import segment_metrics

class Session:
    def __init__(self, store=None, owner="local"):
        self.store = store or Store()
        self.owner = owner
        self.comparison = None
        self.running = False
        self.speed = 1
        self.seed = 0
        self.config = {}
        self.mode = "side"
        self.segment_starts = []
        self.segments = []
        self.segment_counters = (0, 0, 0)
        self.workload = {}

    def reset(self, policies=None, seed=0, count=20, arrival_rate=.15, nodes=None,
              w_max=300, round_seconds=30, objective="efficiency", max_active=100,
              checkpoint_seconds=0, mode="side", trace=None, large=False,
              source="synthetic", assumed_memory=8):
        policies = policies or ["efficiency", "waitguard"]
        if mode not in ("side", "switch") or (mode == "side" and not 2 <= len(policies) <= 4) or (mode == "switch" and len(policies) != 1):
            raise ValueError("Side mode needs 2–4 policies; switch mode needs one")
        if any(p not in LABELS for p in policies):
            raise ValueError("Unknown policy")
        if source not in ("synthetic", "gavel"):
            raise ValueError("Unknown workload source")
        from profiler.published import gavel_nodes, gavel_workload
        nodes = [Node(**n) for n in nodes] if nodes else (gavel_nodes() if source == "gavel" else default_nodes())
        jobs = ([Job(**j) for j in trace] if trace is not None else
                gavel_workload(seed, count, arrival_rate, assumed_memory) if source == "gavel" else
                synthetic(seed, count, arrival_rate, large))
        config = dict(w_max=w_max, round_seconds=round_seconds, objective=objective,
                      max_active=max_active, checkpoint_seconds=checkpoint_seconds)
        comparison = Comparison(nodes, jobs, policies, **config)
        self.comparison, self.running, self.seed, self.mode = comparison, False, seed, mode
        self.config = dict(**config, nodes=[asdict(n) for n in nodes], jobs=[asdict(j) for j in jobs],
                           policies=policies, mode=mode, source=source, assumed_memory=assumed_memory,
                           owner=self.owner)
        self.segment_starts = [0]
        self.segments = []
        self.segment_counters = (0, 0, 0)
        self.workload = dict(seed=seed, count=count, arrival_rate=arrival_rate,
                             large=large, trace=trace, source=source, assumed_memory=assumed_memory)
        return self.snapshot()

    def snapshot(self):
        if not self.comparison:
            return {"running": False, "runs": [], "mode": self.mode}
        runs = []
        for run in self.comparison.runs:
            snap = run.snapshot()
            snap["events"] = run.events
            snap["decisions"] = run.decisions[-5:]
            snap["history"] = run.history
            if self.mode == "switch":
                start = self.segment_starts[-1]
                snap["segments"] = self.segments + [dict(start=start, end=run.now,
                    scheduler=run.name, metrics=segment_metrics(run, start, self.segment_counters))]
            runs.append(snap)
        return dict(running=self.running, speed=self.speed, mode=self.mode, runs=runs)

    def step(self):
        if self.comparison:
            self.comparison.step()
            if self.mode == "switch":
                run = self.comparison.runs[0]
                if run.history and run.history[-1]["time"] == run.now:
                    run.history[-1] = {"time": run.now, "segment": run.name, **segment_metrics(
                        run, self.segment_starts[-1], self.segment_counters)}
            if self.comparison.done:
                self.running = False
        return self.snapshot()

    def switch(self, name):
        if self.mode != "switch" or not self.comparison:
            raise ValueError("Switch requires switch mode")
        if name not in LABELS:
            raise ValueError("Unknown scheduler")
        run = self.comparison.runs[0]
        if name != run.name:
            start = self.segment_starts[-1]
            self.segments.append(dict(start=start, end=run.now, scheduler=run.name,
                metrics=segment_metrics(run, start, self.segment_counters)))
            self.segment_starts.append(run.now)
            self.segment_counters = (run.preemptions, run.checkpoint_time, run.decision_seconds)
            run.switch(name)
            run.history.append({"time": run.now, "segment": run.name,
                                **segment_metrics(run, run.now, self.segment_counters)})
        return self.snapshot()

    def add_large(self):
        if not self.comparison:
            raise ValueError("Start a session first")
        for run in self.comparison.runs:
            i = 1
            while f"large-{i}" in run.states:
                i += 1
            # Pick a type with a two-GPU node, or reject the request.
            nodes = [n for n in run.nodes if n.count >= 2]
            if not nodes:
                raise ValueError("Large job requires a node with at least two GPUs")
            rates = {n.gpu_type: 10.0 for n in nodes}
            run.add(Job(f"large-{i}", self.comparison.now, 10000, 2, min(n.memory for n in nodes)/2, rates))
        self.config["jobs"] = [asdict(s.job) for s in self.comparison.runs[0].states.values()]
        return self.snapshot()

    def save(self):
        if not self.comparison:
            raise ValueError("No session")
        return [self.store.save(r, self.seed, self.config) for r in self.comparison.runs]

    def submit(self, data):
        if not self.comparison:
            raise ValueError("Reset a session first")
        job = Job(**data)
        from core.models import validate_job
        for run in self.comparison.runs:
            validate_job(job, run.nodes)
            if job.id in run.states:
                raise ValueError("Duplicate job ID")
        for run in self.comparison.runs:
            run.add(job)
        self.config["jobs"].append(data)
        return self.snapshot()

    def cancel(self, job_id):
        if not self.comparison or any(job_id not in r.states or r.states[job_id].finish is not None
                                      for r in self.comparison.runs):
            raise ValueError("Job missing or already terminal")
        for run in self.comparison.runs:
            run.cancel(job_id)
        return self.snapshot()
