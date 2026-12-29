# Build prompt: Resource-Aware ML Workload Scheduling Platform

Paste everything below into your coding agent at the start of the project, or save it in the repository as `PROJECT.md` and tell the agent to read it first.

---

## Your role
You are helping a final-year Computer Engineering team build a research-grade but small platform. Write clear, tested Python that students can explain in a viva. Prefer simple designs over clever ones.

## Goal
Build a platform that schedules ML training jobs on mixed GPU types. It must:
1. place jobs using per-job, per-GPU-type throughput,
2. never place a job on a GPU whose memory is too small,
3. enforce a tunable waiting limit (`W_max`) so jobs do not starve,
4. run both as a simulator and on Kubernetes, using the same scheduler code,
5. measure what the waiting limit costs in job completion time.

Phase 1 is training jobs only. Model serving, GPU sharing (MIG/MPS/time-slicing), job elasticity and reinforcement learning are out of scope.

## Background
- The base idea is Gavel (Narayanan et al., OSDI 2020): solve for the fraction of time each job should spend on each GPU type, then realise it with preemptive rounds that favour jobs behind their share.
- Aging and heterogeneity-aware fairness already exist (for example FFT, ICS 2025, and OAK, ICPADS 2026). Do not describe this project as the first to do either, in code comments, docs or UI.
- Gavel's published code dates from 2020. Reimplement the policies cleanly; use its repository only as a reference and for measured throughput data, keeping its MIT licence notice.

## Scheduling algorithm (WaitGuard)

State per job `m`: arrival time, remaining iterations, GPUs needed `s_m`, peak memory `v_m`, throughput `T[m][g]`, seconds received on each GPU type, time of last run, time it became urgent.

At every job arrival or completion, recompute target shares `X[m][g]`:
- Set `T[m][g] = 0` if `v_m * 1.10 > memory(g)`.
- Constraints: `X >= 0`; for each job `sum_g X[m][g] <= 1`; for each type `sum_m s_m * X[m][g] <= count(g)`; `X[m][g] = 0` where `T[m][g] = 0`.
- Normalised throughput: `n_m = sum_g T[m][g] * X[m][g] / throughput_m_under_equal_share`.
- Policy `efficiency`: maximise `sum_m n_m`.
- Policy `fairness`: maximise `min_m n_m * s_m`.

Each round (default 360 s in experiments, 30 s in development):
1. `waited = now - last_run` (or since admission if never run). If `waited >= W_max`, mark urgent and record when.
2. Place urgent jobs first, ordered by time they became urgent (ties: arrival, then job id), each on the feasible free type with the highest `T[m][g]`.
3. Order the other jobs by deficit `X[m][g] / received_fraction[m][g]` (treat never-received with `X > 0` as highest). Place greedily; skip a job that does not fit.
4. Never give a job two placements in a round. A multi-GPU job gets all its GPUs on one type, on one node if possible, or none.
5. Jobs that keep the same GPUs continue without restart. Others checkpoint and stop.
6. A job that runs stops being urgent.

Admission control: at most `N` active jobs. Extra submissions wait in an admission queue, and that time is recorded separately.

Property to test: when every active job needs one GPU, with no failures, at most `N` active jobs, round length `R` and `G` feasible GPUs for a job, the gap between runs is at most `W_max + ceil(N / G) * R`. Write a randomised test for this. If it fails, stop and tell us; do not loosen the test. Claim no bound for multi-GPU jobs.

`W_max = None` turns the guard off.

## Baselines
Implement behind the same `Policy` interface: FIFO, shortest remaining time first, least attained service, Gavel-style fairness without guard, efficiency without guard. Default kube-scheduler is compared only on Kubernetes.

## Architecture
```
core/        pure Python: models, policies, round scheduler, admission (no Kubernetes imports)
sim/         discrete-event simulator, trace loader, workload generator
profiler/    short runs measuring iterations/s and peak memory (PyTorch, pynvml)
controller/  Kopf operator, MLJob custom resource, pod creation and preemption
api/         FastAPI: submit, list, cancel, job history
dashboard/   Streamlit
jobsdk/      tiny library for user scripts: checkpoint, resume, report progress, handle SIGTERM
experiments/ configs, run scripts, plots
tests/
deploy/      kind/k3s and KWOK manifests
```

Stack: Python 3.11+, cvxpy with HiGHS, NumPy, Pandas, FastAPI, SQLite (PostgreSQL later), Kubernetes Python client, Kopf, KWOK, PyTorch, Prometheus, DCGM exporter (real GPUs only), Streamlit, pytest, Docker.

Kubernetes approach: the controller owns the pods. Each scheduled job gets one pod per GPU with a node selector for the chosen type. Preemption sends SIGTERM, waits for the checkpoint, then deletes the pod. Persistent volumes hold checkpoints. Confirm current API behaviour in official documentation before coding it.

## Data and metrics
- Arrivals and durations: Microsoft Philly trace, plus a seeded synthetic generator.
- Throughput: published Gavel measurements and our own profiles. Label which is which.
- Metrics: average and p99 completion time; average, p99 and max wait; jobs exceeding `W_max`; makespan; GPU utilisation; finish-time fairness; OOM failures; scheduling and preemption overhead; admission queue time.

## Milestones
Finish one, show the evidence, and wait for our approval before the next.

| # | Deliverable | Done when |
| --- | --- | --- |
| 1 | Data models, policy interface, FIFO, simulator | A hand-worked 3-job, 2-GPU example matches the simulator exactly |
| 2 | Other baselines and LP policies | Unit tests pass; a homogeneous cluster gives the expected fair split |
| 3 | WaitGuard and admission control | The bound test passes over at least 1,000 random seeds |
| 4 | Experiments and plots | One command reproduces the `W_max` sweep and ablations with fixed seeds |
| 5 | MLJob resource and controller on KWOK | Submit, schedule, preempt and finish work end to end |
| 6 | Job SDK and profiler | A real PyTorch job resumes from checkpoint with no lost iterations |
| 7 | API and dashboard | Shows queue, placements, waits and the reason for each decision |
| 8 | Real-GPU trial | Results compared with the simulator, differences reported |

## Rules
- Start by summarising this brief, listing your assumptions and questions, and proposing the plan for milestone 1. Write no code until we reply.
- Never invent results, throughput numbers or citations. Mark simulated results as simulated.
- If our design is wrong or a simpler option exists, say so before building.
- Seed all randomness and keep configuration in files.
- Treat submitted user code as untrusted: non-root containers, resource limits, no host mounts, no secrets in job pods.
- Ask before adding a major dependency, renting cloud resources or deleting data.
- After each milestone, explain in plain words what was built and how we can defend it in a viva.