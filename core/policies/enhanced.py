"""Experimental WaitGuard+ policy for simulation and ablation."""
from core.policies.base import allocations, arrival_key
from core.policies.shares import SharePolicy

class EnhancedPolicy(SharePolicy):
    def __init__(self, objective="efficiency", w_max=300, *, retention=True,
                 packing=True, reservation=True, bounded_score=True):
        super().__init__(objective, w_max)
        self.retention = retention
        self.packing = packing
        self.reservation = reservation
        self.bounded_score = bounded_score
        self.last_reservations = []
        self.checkpoint_seconds = 0.0
        self.round_seconds = 30.0

    def best_fit(self, state, free):
        choices = allocations(state, free)
        if not choices:
            return ()
        old = state.placement
        def key(group):
            gpu = group[0]
            speed = state.job.rate(gpu.gpu_type, gpu.memory)
            keep = bool(old) and old[0].node == gpu.node and set(old) <= free
            spare = sum(g.node == gpu.node for g in free) - len(group)
            return (-speed, 0 if self.retention and keep else 1,
                    spare if self.packing else 0, gpu.node, gpu.index)
        chosen = min(choices, key=key)
        if self.retention and old and old[0].node == chosen[0].node and set(old) <= free:
            chosen = old
        free.difference_update(chosen)
        return chosen

    def schedule(self, jobs, gpus, now):
        jobs = sorted(jobs, key=arrival_key)
        shares = self.shares_for(jobs, gpus)
        free, result = set(gpus), {}
        self.last_reservations = []
        urgent = []
        for s in jobs:
            if self.w_max is not None and s.waited(now) >= self.w_max:
                origin = s.last_end if s.last_end is not None else s.admitted
                if s.urgent_since is None:
                    s.urgent_since = (origin if origin is not None else now) + self.w_max
                urgent.append(s)
        for s in sorted(urgent, key=lambda s: (s.urgent_since, arrival_key(s))):
            group = self.best_fit(s, free)
            if group:
                result[s.job.id] = group

        # Protect a partially free node for an ageing multi-GPU job.
        # This can leave GPUs idle, so it is measured in the experiments.
        if self.reservation and self.w_max is not None:
            for s in sorted(jobs, key=lambda s: (-s.waited(now), arrival_key(s))):
                if (s.job.id in result or s.job.gpus < 2 or
                    s.waited(now) < self.w_max / 2):
                    continue
                nodes = {g.node for g in gpus if s.job.rate(g.gpu_type, g.memory) > 0}
                feasible = [n for n in nodes if sum(g.node == n for g in gpus) >= s.job.gpus]
                available = [(sum(g.node == n for g in free), n) for n in feasible]
                available = [(count, n) for count, n in available if count > 0]
                if not available:
                    continue
                # If it fits now, start it. Otherwise hold the free slots on one node.
                group = self.best_fit(s, set(free))
                if group:
                    free.difference_update(group)
                    result[s.job.id] = group
                else:
                    _, node = min(available, key=lambda item: (-item[0], item[1]))
                    held = {g for g in free if g.node == node}
                    free.difference_update(held)
                    self.last_reservations.append({"job": s.job.id, "node": node,
                        "gpus": [f"{g.node}/{g.index}" for g in sorted(held)]})
                break  # At most one early reservation per round.

        pairs = []
        for s in jobs:
            if s.job.id in result:
                continue
            elapsed = max(1.0, now - (s.admitted if s.admitted is not None else now))
            for t in sorted({g.gpu_type for g in gpus}):
                target = shares.get((s.job.id, t), 0)
                if target <= 1e-8:
                    continue
                received = s.received.get(t, 0) / elapsed
                score = (target / (target + received) if self.bounded_score else
                         float("inf") if received == 0 else target / received)
                old = s.placement
                if (self.retention and old and old[0].gpu_type == t and set(old) <= free):
                    score += min(.25, self.checkpoint_seconds / max(1.0, self.round_seconds))
                pairs.append((-score, arrival_key(s), -target, t, s))
        for _, _, _, t, s in sorted(pairs, key=lambda p: p[:4]):
            if s.job.id in result:
                continue
            typed = {g for g in free if g.gpu_type == t}
            group = self.best_fit(s, typed)
            if group:
                result[s.job.id] = group
                free.difference_update(group)
        for s in jobs:
            if s.job.id not in result:
                group = self.best_fit(s, free)
                if group:
                    result[s.job.id] = group
        return result
