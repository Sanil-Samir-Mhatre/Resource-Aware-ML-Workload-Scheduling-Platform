"""Placement helpers shared by all policies."""
from collections import defaultdict
from typing import Protocol
from core.models import GPU, State

Placement = dict[str, tuple[GPU, ...]]

class Policy(Protocol):
    def schedule(self, jobs: list[State], gpus: tuple[GPU, ...], now: float) -> Placement: ...

def arrival_key(s: State):
    return (s.job.arrival, s.job.id)

def allocations(s: State, free: set[GPU], order=None) -> list[tuple[GPU, ...]]:
    by_node = defaultdict(list)
    for gpu in (order if order is not None else sorted(free)):
        if gpu not in free:
            continue
        if s.job.rate(gpu.gpu_type, gpu.memory) > 0:
            by_node[gpu.node].append(gpu)
    return [tuple(group[:s.job.gpus]) for group in by_node.values()
            if len(group) >= s.job.gpus]

def place(s: State, free: set[GPU], mode: str = "fast", order=None) -> tuple[GPU, ...]:
    choices = allocations(s, free, order)
    if not choices:
        return ()
    if mode == "first":
        chosen = choices[0]
    else:
        chosen = min(choices, key=lambda a: (-s.job.rate(a[0].gpu_type, a[0].memory), a))
    if s.placement and set(s.placement) <= free and len(s.placement) == s.job.gpus:
        old = s.placement
        if mode == "first" or s.job.rate(old[0].gpu_type, old[0].memory) == s.job.rate(chosen[0].gpu_type, chosen[0].memory):
            chosen = old
    free.difference_update(chosen)
    return chosen

class OrderedPolicy:
    def __init__(self, name: str):
        self.name = name

    def schedule(self, jobs, gpus, now):
        free = set(gpus)
        result = {}
        if self.name in ("kubernetes", "fifo"):
            # Both are nonpreemptive. Retain running allocations first.
            for s in sorted(jobs, key=arrival_key):
                if s.placement and set(s.placement) <= free:
                    result[s.job.id] = s.placement
                    free.difference_update(s.placement)
            ordered = sorted((s for s in jobs if s.job.id not in result), key=arrival_key)
        elif self.name == "las":
            ordered = sorted(jobs, key=lambda s: (sum(s.received.values()) * s.job.gpus, arrival_key(s)))
        elif self.name == "srtf":
            def remaining_time(s):
                rates = [s.job.rate(g.gpu_type, g.memory) for g in gpus
                         if sum(h.node == g.node for h in gpus) >= s.job.gpus]
                best = max(rates, default=0)
                return s.remaining / best if best else float("inf")
            ordered = sorted(jobs, key=lambda s: (remaining_time(s), arrival_key(s)))
        else:
            raise ValueError(self.name)
        for s in ordered:
            if self.name == "kubernetes":
                # The default-scheduler approximation has no model speed or memory profile.
                by_node = defaultdict(list)
                for gpu in gpus:
                    if gpu in free:
                        by_node[gpu.node].append(gpu)
                allocation = next((tuple(group[:s.job.gpus]) for group in by_node.values()
                                   if len(group) >= s.job.gpus), ())
                free.difference_update(allocation)
            else:
                allocation = place(s, free, "fast", gpus)
            if allocation:
                result[s.job.id] = allocation
        return result
