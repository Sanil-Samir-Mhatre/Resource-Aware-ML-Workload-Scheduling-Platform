"""Round-based simulator. All times are simulated seconds."""
from dataclasses import replace
from core.models import Job, Node, State, inventory, validate_job
from core.policies import make_policy

class Simulator:
    def __init__(self, nodes: list[Node], jobs: list[Job], policy="waitguard",
                 round_seconds=30.0, w_max=300.0, objective="efficiency",
                 max_active=100, checkpoint_seconds=0.0, memory_filter=True):
        if round_seconds <= 0 or max_active < 1 or checkpoint_seconds < 0:
            raise ValueError("Invalid simulation configuration")
        if len({j.id for j in jobs}) != len(jobs):
            raise ValueError("Duplicate job ID")
        self.nodes, self.gpus = nodes, inventory(nodes)
        self.config = dict(policy=policy, round_seconds=round_seconds, w_max=w_max,
                           objective=objective, max_active=max_active,
                           checkpoint_seconds=checkpoint_seconds, memory_filter=memory_filter)
        self.policy = make_policy(policy, w_max, objective)
        self.configure_policy()
        self.name = policy
        self.states = {}
        self.pending = []
        self.now = 0.0
        self.events = []
        self.decisions = []
        self.switches = []
        self.history = []
        self.preemptions = 0
        self.oom_failures = 0
        self.checkpoint_time = 0.0
        self.decision_seconds = 0.0
        for j in jobs:
            self.add(j)

    def add(self, job):
        validate_job(job, self.nodes)
        if job.id in self.states:
            raise ValueError("Duplicate job ID")
        self.states[job.id] = State(job, job.iterations)
        self.pending.append(job.id)

    def switch(self, name):
        # Calls occur between steps, which are round boundaries.
        if name == self.name:
            return
        self.policy = make_policy(name, self.config["w_max"], self.config["objective"])
        self.configure_policy()
        self.switches.append(dict(time=self.now, previous=self.name, scheduler=name))
        self.name = name

    def configure_policy(self):
        if hasattr(self.policy, "checkpoint_seconds"):
            self.policy.checkpoint_seconds = self.config["checkpoint_seconds"]
            self.policy.round_seconds = self.config["round_seconds"]

    def cancel(self, job_id):
        s = self.states[job_id]
        if s.finish is not None:
            raise ValueError("Job is already terminal")
        s.cancelled, s.finish, s.placement = True, self.now, ()
        if job_id in self.pending:
            self.pending.remove(job_id)

    @property
    def done(self):
        return all(s.finish is not None for s in self.states.values())

    def event(self, kind, s, start, end, gpu_type=None):
        if end > start:
            self.events.append(dict(job=s.job.id, state=kind, start=start,
                                    end=end, gpu_type=gpu_type, scheduler=self.name))

    def step(self):
        import time
        if self.done:
            return
        now, end = self.now, self.now + self.config["round_seconds"]
        active = [s for s in self.states.values() if s.admitted is not None and s.finish is None]
        pending = sorted((self.states[i] for i in self.pending
                          if self.states[i].job.arrival <= now),
                         key=lambda s: (s.job.arrival, s.job.id))
        for s in pending[:max(0, self.config["max_active"] - len(active))]:
            s.admitted = now
            self.pending.remove(s.job.id)
            active.append(s)
        eligible = [s for s in active if s.ready_at <= now]
        start = time.perf_counter()
        if self.config["memory_filter"]:
            placements = self.policy.schedule(eligible, self.gpus, now)
        else:
            # Simulation-only ablation. Model an OOM at the attempted placement.
            unconstrained = [replace(s, job=replace(s.job, memory=1e-9)) for s in eligible]
            placements = self.policy.schedule(unconstrained, self.gpus, now)
            for original, modified in zip(eligible, unconstrained):
                original.urgent_since = modified.urgent_since
        self.decision_seconds += time.perf_counter() - start
        free = set(self.gpus) - {g for group in placements.values() for g in group}
        from core.policies.base import allocations
        reasons = {}
        for s in active:
            if s.job.id in placements:
                urgent = (self.name in ("waitguard", "waitguard_plus") and self.config["w_max"] is not None
                          and s.waited(now) >= self.config["w_max"])
                reasons[s.job.id] = "urgent" if urgent else {
                    "kubernetes": "first feasible node", "fifo": "arrival order",
                    "srtf": "shortest remaining time", "las": "least attained service",
                    "fairness": "fair share deficit", "efficiency": "efficiency share deficit",
                    "waitguard": "share deficit or backfill",
                    "waitguard_plus": "enhanced placement or early service"}[self.name]
            else:
                reasons[s.job.id] = ("checkpointing" if s.ready_at > now else
                    "no feasible free GPU group" if not allocations(s, free) else "policy priority")
        self.decisions.append(dict(time=now, scheduler=self.name,
                                   reasons=reasons,
                                   reservations=getattr(self.policy, "last_reservations", []),
                                   placements={k: [f"{g.node}/{g.index}" for g in v]
                                               for k, v in placements.items()}))
        executed = {}
        for s in active:
            allocation = placements.get(s.job.id, ())
            if s.placement and s.placement != allocation:
                self.preemptions += 1
                cost = self.config["checkpoint_seconds"]
                s.ready_at = now + cost
                if cost:
                    self.event("checkpointing", s, now, min(end, s.ready_at))
                    self.checkpoint_time += min(end, s.ready_at) - now
                    allocation = ()
            elif s.ready_at > now:
                self.event("checkpointing", s, now, min(end, s.ready_at))
                self.checkpoint_time += min(end, s.ready_at) - now
            s.placement = allocation
            if allocation:
                gpu = allocation[0]
                rate = s.job.rate(gpu.gpu_type, gpu.memory)
                if rate <= 0:
                    oom = s.job.memory * 1.10 > gpu.memory
                    self.oom_failures += int(oom)
                    s.finish, s.failed, s.placement = now, True, ()
                    reasons[s.job.id] = "simulated OOM" if oom else "missing throughput profile"
                    continue
                executed[s.job.id] = [f"{g.node}/{g.index}" for g in allocation]
                duration = min(end - now, s.remaining / rate)
                s.remaining = max(0.0, s.remaining - duration * rate)
                s.received[gpu.gpu_type] = s.received.get(gpu.gpu_type, 0) + duration
                self.event("running", s, now, now + duration, gpu.gpu_type)
                # GPU-seconds for multi-GPU utilisation are recorded on the event.
                self.events[-1]["gpus"] = s.job.gpus
                s.last_end = now + duration
                s.urgent_since = None
                if s.remaining <= 1e-8:
                    s.remaining = 0
                    s.finish = now + duration
                    s.placement = ()
                elif now + duration < end:
                    self.event("waiting", s, now + duration, end)
            else:
                self.event("waiting", s, max(now, s.ready_at), end)
            if not allocation and s.ready_at > now:
                reasons[s.job.id] = "checkpointing"
        self.decisions[-1]["placements"] = executed
        self.now = end
        from metrics.compute import compute
        self.history.append({"time": self.now, **compute(self)})

    def run(self, max_rounds=10000):
        for _ in range(max_rounds):
            if self.done:
                break
            self.step()
        return self

    def snapshot(self):
        from metrics.compute import compute
        return dict(time=self.now, done=self.done, scheduler=self.name,
                    metrics=compute(self), switches=self.switches,
                    jobs=[dict(id=s.job.id, remaining=s.remaining, admitted=s.admitted,
                               finish=s.finish, cancelled=s.cancelled, failed=s.failed,
                               placement=[f"{g.node}/{g.index}" for g in s.placement])
                          for s in self.states.values()])
