# Methodology and limitations

## Scheduling

A GPU allocation is exclusive. A job needs all requested GPUs on one node and one GPU type. Its memory estimate is multiplied by 1.10 before checking per-device capacity. Jobs that cannot fit anywhere are rejected.

The LP uses per-job throughput and GPU-type capacity. The equal-share reference distributes feasible capacity proportionally, capped at a full allocation per job. Efficiency maximizes normalized throughput. Fairness maximizes the minimum normalized throughput times GPU count, then maximizes throughput among optimal solutions. The implementation uses HiGHS through CVXPY when available and SciPy otherwise.

The round mechanism orders job/type pairs by target share divided by received time fraction. It greedily assigns feasible GPUs and backfills unused capacity. WaitGuard first considers jobs whose continuous wait reaches the configured limit, ordered by when they became urgent. A job that keeps its GPUs continues. A moved job checkpoints. A missing waiting limit disables the guard.

The Kubernetes approximation uses arrival order and the first node with enough free GPUs. It does not inspect job speed or memory when choosing a node. A simulated memory mismatch produces an OOM failure. An absent throughput profile produces a failed run for that job. FIFO uses arrival order and the fastest feasible free GPU. Both retain running allocations. Shortest remaining time uses remaining iterations divided by the best feasible rate. Least attained service uses received GPU-seconds. This is a simplified Tiresias-style policy, and is not a full Tiresias implementation. The fairness and efficiency policies use the same LP and round mechanism as WaitGuard.

## Waiting bound

For the stated single-GPU, failure-free case, the test checks each gap from admission or the end of the previous run to the next start against W_max + ceil(N/G) times R. N is the active-job limit and G is the number of feasible GPUs for that job. The test suite includes 1,000 homogeneous and 250 heterogeneous seeded cases. This is empirical testing, not a proof. No bound is claimed for multi-GPU jobs, admission time, failed jobs or real-cluster delays. Checkpoint delays can also invalidate the stated ideal bound.

## Metrics

All time values use seconds. Completion is finish minus submission. Mean and p99 completion use completed jobs and are displayed with the unfinished count. Wait totals accumulate admitted waiting intervals. Maximum wait and starvation count use the longest continuous gap between runs, including checkpoint delay in that gap. A job is counted as starved when a gap strictly exceeds W_max. With the limit disabled there is no starvation threshold and the count is zero.

Admission time is reported separately. In simulation, admissions and placements occur on round boundaries, so this includes boundary quantization. GPU utilisation is GPU-seconds running divided by available GPU-seconds over the observed makespan. Makespan begins at the first arrival and ends at the last terminal event for completed runs. Throughput is completed jobs per second of makespan.

Finish-time fairness is the worst completion-time slowdown relative to isolated execution on the job's fastest feasible GPU type. Lower is better. Percentiles use linear interpolation. Checkpoint overhead is elapsed checkpoint time summed across jobs. Decision time is measured wall-clock CPU-side scheduling latency and can vary between identical runs. It is excluded from deterministic simulated-metric equality tests.

Changes use 100 times (WaitGuard minus baseline) divided by baseline. A zero baseline yields an absolute difference. Only side-by-side runs show live improvement figures. Switch segments carry different cluster states and are not directly comparable.

## Experimental design

Synthetic seeds control arrivals, job sizes and profiles. Each scheduler receives the same jobs and hardware. Reports repeat at least ten seeds and show sample standard deviation. A single run is a demonstration. Real replay is sequential and should use a dedicated clean GPU pool with identical software, profiles and background load.

The simulator advances in whole scheduling rounds. A job may finish within a round, but freed capacity is reused at the next boundary. Simulated checkpoint cost delays the job's next eligible boundary and does not occupy a GPU. These choices can reduce utilisation relative to a continuous scheduler. The simulation-only memory ablation records an OOM for an invalid placement attempt.

## Cluster limitations

The Kubernetes controller polls every two seconds, so event times and utilisation are estimates. It relies on a shared PVC and atomic checkpoint metadata. Real scripts must save model, optimizer, RNG and data-loader state for exact resume. The example handles model, optimizer and CPU/CUDA RNG state. Distributed scripts must synchronize ranks at checkpoint boundaries.

The actual default kube-scheduler may use its own scoring and preemption. Its comparison uses node affinity for the configured GPU pool and single-GPU pods. It receives no model speed or memory constraints. Other modes use logical slots and node affinity. Kubernetes selects the physical GPU. Multi-GPU rank startup is coordinated by the training process, and a headless service supplies rendezvous. Pending rank groups reserve their logical slots.

The operator retains completed resources and its journal. It assumes one controller replica and a dedicated namespace. The adapter and deployment manifests have offline tests. Live KWOK, real-GPU scheduling, restart recovery and storage behaviour require cluster validation. A real replay must not be interpreted as a measured result until it has actually run.

## Research claims

WaitGuard integrates a heterogeneity-aware allocation policy with an explicit waiting override. Heterogeneity awareness and aging already exist in prior work. This project makes no claim to be the first such scheduler or to outperform every baseline. Colab's scheduler is not reproduced.

Primary references include [Gavel, OSDI 2020](https://www.usenix.org/conference/osdi20/presentation/narayanan-deepak), [the Gavel repository](https://github.com/stanford-futuredata/gavel), [the Microsoft Philly trace](https://github.com/msr-fiddle/philly-traces), [Kubernetes pod termination](https://kubernetes.io/docs/concepts/workloads/pods/pod-termination/), [device plugins](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/) and [the scheduling framework](https://kubernetes.io/docs/concepts/scheduling-eviction/scheduling-framework/). Read the original papers before citing claims about other systems.
