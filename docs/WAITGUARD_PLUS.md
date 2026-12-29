# Experimental WaitGuard+

## Open the lab

From the repository root, run

    python -m streamlit run simple_app.py --server.port 8502

Open http://localhost:8502 and choose **WaitGuard Plus** in the sidebar. The
**Gavel vs WaitGuard** page also links to the lab. The existing dashboard and
the original comparison remain available. No API key, database or GPU is needed.

The four main buttons use the same job inputs and waiting limits as the original
comparison page. Each button runs three virtual clusters and replays their GPU
assignments on one clock. Use Play, Pause, Step and Restart to inspect a round.
The checkpoint time slider defaults to zero for those four examples. Set it above
zero to model the cost of saving progress when a running job is interrupted.
The additional stress tests include multi-GPU jobs and nonzero checkpoint costs.

## What is being compared

The baseline is a local, simplified Gavel-inspired efficiency policy. It uses a
linear program for target GPU-type shares and a greedy round allocator. It does
not run Stanford's original Gavel implementation. WaitGuard adds a priority
rule for jobs whose continuous wait reaches the configured limit. WaitGuard+
retains that rule and experiments with the changes below.

| Change | Implementation | Possible cost |
| --- | --- | --- |
| Retention | Add at most 0.25 to a share score when the current GPU allocation can be kept. The bonus depends on checkpoint time divided by round duration. | A job can keep GPUs ahead of another job with a larger share deficit. |
| Packing | At equal speed and retention preference, choose the node with fewer free slots left after placement. | A local choice can be poor for later arrivals. |
| Early reservation | After half the waiting limit, hold free slots on one feasible node for at most one waiting multi-GPU job per round. Urgent jobs are placed first. | Held GPUs can sit idle. |
| Bounded score | Use target / (target + received) before adding the retention bonus. | The score changes the size of the bonus relative to share differences. |

For positive received share the bounded score is a monotonic transformation of
target / received. On its own it generally preserves the ranking. Its main
effect here is on the interaction with the retention bonus. Do not count it as
an independently proven improvement.

The waiting limit triggers priority at round boundaries. It does not guarantee
that a job can obtain a suitable GPU by that time. Admission waiting is measured
separately from the guard's admitted-job waiting time. The simulator only
supports allocations on one node and models checkpoints at round boundaries.

## Reading results

Green GPU slots are running jobs, orange slots are reserved, and white slots
are free. The results table compares the completed runs. Lower completion time,
waiting time and interruption counts are generally preferable. Higher GPU
utilisation means more capacity was used for work, but is not sufficient by
itself to judge fairness. A positive percentage means the measured value rose.

Use **Test each placement change separately** to disable one change at a time.
These tests use the same jobs and configuration. They do not establish that
each feature is independently beneficial, since features can interact.
The two long specialist examples can take around 10–20 seconds to calculate
on first use. Results are cached for subsequent visits.

## Research limits

This is an experimental heuristic. The examples do not establish novelty,
general superiority, or production readiness. Compare against the actual
Gavel implementation, run many seeds and workloads, report distributions and
costs, and test ablations before making a research claim. A local best-fit
placement and a fixed reservation threshold are deliberately simple.

Relevant background

- [Gavel, OSDI 2020](https://cs.stanford.edu/~deepakn/assets/papers/gavel-osdi20.pdf)
- [Gavel source](https://github.com/stanford-futuredata/gavel)
- [GPU fragmentation research, USENIX ATC 2023](https://www.usenix.org/conference/atc23/presentation/weng)

The policy is in `core/policies/enhanced.py`, workloads are in
`sim/enhanced_workloads.py`, and the page is in
`pages/2_WaitGuard_Plus.py`.
