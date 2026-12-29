"""Shared, deterministic scheduling data structures."""
from dataclasses import dataclass, field
import math
from typing import Mapping

@dataclass(frozen=True)
class Node:
    id: str
    gpu_type: str
    count: int
    memory: float  # GiB per GPU

@dataclass(frozen=True, order=True)
class GPU:
    node: str
    index: int
    gpu_type: str
    memory: float

@dataclass(frozen=True)
class Job:
    id: str
    arrival: float
    iterations: float
    gpus: int
    memory: float
    throughput: Mapping[str, float]  # job iterations/second for the entire allocation

    def rate(self, gpu_type: str, memory: float) -> float:
        return self.throughput.get(gpu_type, 0.0) if self.memory * 1.10 <= memory else 0.0

@dataclass
class State:
    job: Job
    remaining: float
    admitted: float | None = None
    last_end: float | None = None
    urgent_since: float | None = None
    received: dict[str, float] = field(default_factory=dict)
    placement: tuple[GPU, ...] = ()
    finish: float | None = None
    ready_at: float = 0.0
    cancelled: bool = False
    failed: bool = False

    def waited(self, now: float) -> float:
        origin = self.last_end if self.last_end is not None else self.admitted
        return max(0.0, now - (origin if origin is not None else now))

def inventory(nodes: list[Node]) -> tuple[GPU, ...]:
    if len({n.id for n in nodes}) != len(nodes):
        raise ValueError("Node IDs must be unique")
    if not nodes or any(n.count < 1 or not math.isfinite(n.memory) or n.memory <= 0 for n in nodes):
        raise ValueError("Invalid node capacity")
    for gpu_type in {n.gpu_type for n in nodes}:
        if len({n.memory for n in nodes if n.gpu_type == gpu_type}) > 1:
            raise ValueError("Use distinct GPU types for different memory capacities")
    return tuple(GPU(n.id, i, n.gpu_type, n.memory)
                 for n in nodes for i in range(n.count))

def validate_job(job: Job, nodes: list[Node]) -> None:
    if (not job.id or not all(math.isfinite(v) for v in
            [job.arrival, job.iterations, job.memory, *job.throughput.values()])
        or job.arrival < 0 or job.iterations <= 0 or job.gpus < 1 or job.memory <= 0):
        raise ValueError("Invalid job fields")
    if any(v < 0 for v in job.throughput.values()):
        raise ValueError("Negative throughput")
    if not any(n.count >= job.gpus and job.rate(n.gpu_type, n.memory) > 0 for n in nodes):
        raise ValueError(f"{job.id}: no feasible single-node GPU allocation")
