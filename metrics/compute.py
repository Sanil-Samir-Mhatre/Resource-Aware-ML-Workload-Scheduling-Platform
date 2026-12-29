"""One set of definitions for simulated and recorded cluster events."""
import math
from dataclasses import replace
from statistics import mean
from types import SimpleNamespace

def percentile(values, p):
    if not values:
        return 0.0
    v = sorted(values)
    x = (len(v) - 1) * p
    lo, hi = math.floor(x), math.ceil(x)
    return v[lo] + (v[hi] - v[lo]) * (x - lo)

def average(values):
    return mean(values) if values else 0.0

def compute(run):
    now = run.now
    states = list(run.states.values())
    completed = [s for s in states if s.finish is not None and not s.cancelled and not s.failed]
    completion = [s.finish - s.job.arrival for s in completed]
    waits = {s.job.id: 0.0 for s in states if s.admitted is not None}
    gaps = {s.job.id: 0.0 for s in states if s.admitted is not None}
    last_run_end = {}
    running = checkpoint = 0.0
    for e in run.events:
        duration = e["end"] - e["start"]
        jid = e["job"]
        if e["state"] == "running":
            running += duration * e.get("gpus", 1)
            last_run_end[jid] = e["end"]
        elif e["state"] == "waiting":
            waits[jid] = waits.get(jid, 0) + duration
            origin = last_run_end.get(jid, run.states[jid].admitted)
            gaps[jid] = max(gaps.get(jid, 0), e["end"] - origin)
        elif e["state"] == "checkpointing":
            checkpoint += duration
    w = list(waits.values())
    limit = run.config.get("w_max")
    # Count each job once if any continuous wait exceeded the threshold.
    starved = sum(v > limit for v in gaps.values()) if limit is not None else 0
    finish_time = max((s.finish for s in states if s.finish is not None), default=0) if run.done else now
    first = min((s.job.arrival for s in states), default=0)
    span = max(0.0, finish_time - first)
    # Capacity integral excludes initial idle time before the first arrival.
    util = running / (span * len(run.gpus)) if span and run.gpus else 0.0
    slowdowns = []
    for s in completed:
        best = max(s.job.rate(g.gpu_type, g.memory) for g in run.gpus
                   if sum(h.node == g.node for h in run.gpus) >= s.job.gpus)
        isolated = s.job.iterations / best
        slowdowns.append((s.finish - s.job.arrival) / isolated)
    admission = [max(0, (s.admitted if s.admitted is not None else now) - s.job.arrival)
                 for s in states if s.job.arrival <= now]
    queued = sum(s.job.arrival <= now and s.admitted is not None and s.finish is None
                 and not s.placement and s.ready_at <= now for s in states)
    return dict(avg_completion=average(completion), p99_completion=percentile(completion, .99),
                avg_wait=average(w), p99_wait=percentile(w, .99),
                max_wait=max(gaps.values(), default=0), starved=starved,
                makespan=span, throughput=len(completed)/span if span else 0,
                utilisation=util, finish_fairness=max(slowdowns, default=0),
                oom_failures=getattr(run, "oom_failures", 0), preemptions=run.preemptions,
                checkpoint_overhead=checkpoint, decision_seconds=run.decision_seconds,
                admission_queue_time=average(admission), completed=len(completed),
                unfinished=sum(s.finish is None for s in states), queue_length=queued)

DIRECTION = {
    "avg_completion": "lower", "p99_completion": "lower", "avg_wait": "lower",
    "p99_wait": "lower", "max_wait": "lower", "starved": "lower",
    "makespan": "lower", "throughput": "higher", "utilisation": "higher",
    "finish_fairness": "lower", "oom_failures": "lower", "preemptions": "lower",
    "checkpoint_overhead": "lower", "decision_seconds": "lower",
    "admission_queue_time": "lower", "queue_length": "lower", "completed": "higher"
}

def change(ours, baseline, direction):
    delta = ours - baseline
    verdict = "same" if abs(delta) < 1e-9 else (
        "better" if (delta < 0) == (direction == "lower") else "worse")
    return dict(value=100 * delta / baseline if baseline else delta,
                unit="%" if baseline else "difference", verdict=verdict,
                direction=direction)

def segment_metrics(run, start, counters):
    """Measure only the interval since a switch, retaining carried-in jobs."""
    states = {}
    for key, s in run.states.items():
        if s.job.arrival > run.now or (s.finish is not None and s.finish <= start):
            continue
        job = replace(s.job, arrival=max(start, s.job.arrival))
        states[key] = replace(s, job=job, admitted=max(start, s.admitted)
                              if s.admitted is not None else None)
    events = [{**e, "start": max(start, e["start"])} for e in run.events
              if e["end"] > start and e["job"] in states]
    view = SimpleNamespace(now=run.now, states=states, events=events, gpus=run.gpus,
                           config=run.config, done=run.done,
                           preemptions=run.preemptions-counters[0],
                           checkpoint_time=run.checkpoint_time-counters[1],
                           decision_seconds=run.decision_seconds-counters[2])
    return compute(view)
