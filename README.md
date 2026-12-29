# Resource-aware ML scheduling laboratory

A Python training-job scheduling platform for comparing WaitGuard with shared baselines. The simulator, API, dashboard, experiments and Kubernetes controller use the same job models, policies and metric definitions.

## Streamlit demo

Run the self-contained simulator and its comparison pages with

    python -m pip install -r requirements.txt
    python -m streamlit run simple_app.py

On Streamlit Community Cloud, select `simple_app.py` as the entrypoint.
The sidebar includes Gavel vs WaitGuard and WaitGuard Plus. This demo needs
no API key, GPU or Kubernetes cluster.

## Start locally

Use Python 3.11 or later. From the repository directory, create an environment and install the web and test extras.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[web,test,optimization]"
python run.py
```

Open the Streamlit address printed in the terminal. The API listens on `127.0.0.1:8000`. For a minimal installation, `python -m pip install -e ".[web,test]"` uses SciPy's HiGHS backend when CVXPY/HiGHS are unavailable.

Run the tests with `python -m pytest`. The 1,250 randomized waiting-bound cases may take a minute or two. On a restricted Windows sandbox, set TEMP and TMP to a writable directory inside the workspace before running tests.

## Demonstration

1. Select side by side, WaitGuard and a baseline.
2. Set the arrival rate, seed, layout and waiting limit. Press **Reset with configuration**, then **Start**.
3. Use **Add a large job** to add the same two-GPU job to every cluster. At least one node needs two GPUs.
4. Inspect the headline cards, time series, job timelines and latest placement reasons. Download CSV and the summary.
5. Run the 10-seed report for a synthetic or Gavel workload. The report includes the mean and sample standard deviation.
6. Select switch demo, reset, start, then apply a scheduler change. The next simulated round uses the new policy. Each chart marks the switch and segment metrics are shown separately.

The side-by-side clusters share the same workload and clock. The Kubernetes simulator policy is a deliberately simple approximation of first-come, first-feasible GPU placement. On a cluster the Kubernetes mode submits pods to the actual default scheduler.

## Repository map

| Path | Purpose |
|---|---|
| `core/` | Job and GPU models, policy interface, placement and LP policies |
| `sim/` | Round execution, lockstep comparison, seeded workloads and trace loading |
| `metrics/` | Shared metric definitions, SQLite records and exports |
| `api/` | FastAPI controls, WebSocket updates, optional owner-scoped access |
| `dashboard/` | Streamlit interface |
| `jobsdk/` | Cooperative checkpoint and resume helpers, PyTorch example |
| `profiler/` | PyTorch profiling, profile cache and published table reader |
| `controller/` | Kubernetes adapter, Kopf operator, KWOK emulator and sequential replay |
| `deploy/` | CRD, scoped RBAC, PVC, deployment, Dockerfiles and example nodes |
| `experiments/` | Seed reports, waiting sweeps, plots and trace conversion |
| `tests/` | Hand-worked cases, integration tests and randomized bound tests |

The original brief is in [PROJECT.md](PROJECT.md). The supplied proposal is in [docs/project-reference.txt](docs/project-reference.txt). See [docs/methodology.md](docs/methodology.md) for definitions and limitations.

## Workloads and data

The default workload is synthetic. Its speeds, memory requirements and lengths are illustrative. The optional Gavel workload reads solo rates from the published physical-cluster table. Its job lengths, arrivals and user-selected memory are simulated assumptions. The included table has its original [MIT notice](data/gavel/LICENSE) and [provenance](data/gavel/PROVENANCE.md).

A JSON trace is a list of objects with `id`, `arrival` in seconds, `iterations`, `gpus`, `memory` in GiB and `throughput` mapping GPU types to job iterations per second. A multi-GPU throughput is the rate of the whole allocation. See [experiments/example-trace.json](experiments/example-trace.json). Configure matching node types in the dashboard.

For a local Microsoft Philly `cluster_job_log` file, convert a small window with

```powershell
python -m experiments.philly C:\\data\\cluster_job_log results/philly.json --memory 8 --seed 0 --limit 100
```

Upload the resulting JSON in the dashboard. The converter uses successful single-GPU jobs, preserves submission offsets, sums attempt durations and assigns a seeded Gavel model. Iterations are derived from duration and the selected reference GPU rate. Model assignment and memory are assumptions. The original trace does not supply per-model throughput or memory. The large raw trace is not bundled. See [Microsoft's trace repository](https://github.com/msr-fiddle/philly-traces).

## Experiments

```powershell
python -m experiments.report --seeds 10 --policies efficiency waitguard --output results/report
python -m experiments.sweep --output results/sweep.csv
```

The report writes per-seed metrics, mean and sample standard deviation, and SQLite records. The sweep covers 5, 10, 20 and 40 rounds and guard off under both base objectives. It also records a simulation-only memory-filter ablation. Its SVG plots the guarded sweep. Runs can take time as each round may solve an LP.

## API

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

The API provides `/policies`, `/reset`, `/start`, `/pause`, `/switch`, `/large`, `/state`, `/jobs`, `/jobs/{id}/cancel`, `/save`, `/runs`, `/runs/{id}`, `/export/csv`, `/export/summary`, `/report`, `/cluster/replay`, `/tasks/{id}` and `/metrics`. The WebSocket endpoint is `/stream`. Interactive API documentation is available at `/docs`.

By default this is a trusted, single-user localhost service. To isolate users, set `WAITGUARD_TOKENS` to a JSON object mapping secret bearer tokens to owner names. Each owner gets a separate session and can read only their stored runs. The dashboard accepts a token in its API access panel. Restrict cluster replay with `WAITGUARD_CLUSTER_OWNERS`, a JSON list of owner names. Do not expose the service publicly without TLS, an identity provider and network controls. Tokens belong on the API host and are never passed to job pods.

## Kubernetes and KWOK

Cluster operation requires an existing Kubernetes cluster, a storage class supporting the shared PVC, an image registry and GPU device plugins for real GPUs. No cloud resources are provisioned automatically. The controller image and training image must be built and made available to the cluster.

```powershell
docker build -f deploy/Dockerfile -t YOUR_REGISTRY/waitguard:0.1 .
docker build -f deploy/Dockerfile.training -t YOUR_REGISTRY/waitguard-training:0.1 .
```

Push the images to your registry using your approved credentials. Edit a copy of `deploy/operator.yaml` to set the controller image, allowed training images, actual node names, GPU types and memory capacities. Node names must match Kubernetes node names. The example uses a ReadWriteMany PVC. Apply the CRD and the edited deployment in a dedicated namespace.

```powershell
kubectl apply -f deploy/crd.yaml
kubectl apply -f deploy/operator.yaml
kubectl -n waitguard get pods
```

Use the dashboard's real-cluster mode with a JSON trace, allowlisted image and command. The API host needs a working kubeconfig with permission to create and read MLJobs and read result ConfigMaps in the selected namespace. The replay runs schedulers sequentially, with no overlapping active MLJobs. Results are written under `results/cluster/` and into SQLite. The CLI is also available.

```powershell
python -m controller.replay --namespace waitguard --image YOUR_REGISTRY/waitguard-training:0.1 --trace results/philly.json --policies kubernetes fifo waitguard --command python -m jobsdk.example
```

The real default-scheduler comparator currently supports single-GPU jobs. Other policies create one pod per GPU on one node, with a headless rendezvous service for distributed training. The training script must implement distributed initialization and cooperative checkpoints. The included PyTorch example demonstrates this protocol. GPU indices in the controller are logical slots. The device plugin assigns actual devices.

For a simulated Kubernetes proof, install KWOK using its official instructions and create fake nodes using `deploy/kwok-node.yaml`. Set the node list in the operator configuration to those fake nodes, set `WAITGUARD_KWOK=1` and allowlist the image used in MLJob specs. KWOK mode patches only nodes labelled `kwok.x-k8s.io/node=fake` and produces simulated progress and checkpoints. Make sure node status advertises the GPU resources. KWOK mode must never be used for real-GPU measurements.

The controller uses a shared PVC for journal and checkpoints. It requests graceful pod deletion on preemption, waits for checkpoint metadata, and resumes on the next placement. A real OOM can retry on a larger configured GPU once; a second OOM fails the job. Missing checkpoints on a voluntary stop fail the job. Inspect failed jobs and controller logs before retrying a replay. Completed cluster resources and PVC data are retained for inspection.

The real-cluster adapter has offline manifest tests. A live cluster, KWOK and GPU trial must still be validated in your environment. Use a dedicated GPU pool and a trusted operator namespace. The controller's polling observations are approximate. See the limitations in the methodology document before interpreting cluster measurements.

## Profiling

Install the optional profile dependencies in an appropriate GPU environment. PyTorch and CUDA versions must match the hardware.

```powershell
python -m pip install -e ".[profile]"
python -m profiler.profile --device cuda --output results/profile.json --cache results/profiles.sqlite --model example-linear --batch 64
```

Use `--factory your_module:make_step` to measure a real training step. The factory accepts device and batch size and returns a zero-argument callable. The profiler synchronizes CUDA around the timed steps and records PyTorch peak allocated memory. Its cache is keyed by model, batch size and GPU name. A CPU profile is labelled CPU and cannot establish GPU memory requirements.

## Security and scope

Training pods run as non-root with dropped capabilities, resource requests and limits, no service-account token, and a job-specific PVC subpath. Allowlist images before cluster execution. The prototype does not provide a hardened multi-tenant security boundary. Use admission policies, network isolation, image signing, resource quotas and an audited identity layer before accepting hostile workloads. Model serving, GPU sharing and elasticity are outside phase 1.
