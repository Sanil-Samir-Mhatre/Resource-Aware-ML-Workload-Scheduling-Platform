"""Sequential replay into an already provisioned, dedicated operator namespace."""
import argparse
import json
import time
import uuid
from pathlib import Path
from core.policies import LABELS
from metrics.storage import Store, comparison_csv, summary
from sim.workloads import synthetic, load_trace
from dataclasses import asdict
from controller.runtime import GROUP, VERSION, PLURAL

def replay(jobs, policies, namespace, image, command, seed, output, w_max=300, objective="efficiency", timeout=3600, progress=None, owner="local"):
    from kubernetes import client, config
    config.load_kube_config()
    core, custom = client.CoreV1Api(), client.CustomObjectsApi()
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    store = Store(output / "runs.sqlite")
    rows = []
    for policy in policies:
        if progress: progress(f"Running {policy}")
        if policy not in LABELS: raise ValueError(policy)
        existing = custom.list_namespaced_custom_object(GROUP, VERSION, namespace, PLURAL)["items"]
        if any(o.get("status", {}).get("phase") not in ("completed", "failed") for o in existing):
            raise RuntimeError("Namespace contains unfinished MLJobs")
        run_id = uuid.uuid4().hex[:12]
        for index, job in enumerate(sorted(jobs, key=lambda j: (j.arrival, j.id))):
            spec = dict(iterations=int(job.iterations), gpus=job.gpus, memory=job.memory,
                        throughput=dict(job.throughput), image=image, command=command, policy=policy,
                        wMax=w_max, objective=objective, runId=run_id, arrivalSeconds=job.arrival,
                        expectedJobs=len(jobs), originalId=job.id)
            body = {"apiVersion": GROUP+"/"+VERSION, "kind": "MLJob",
                    "metadata": {"name": f"wg-{run_id}-{index:06d}"}, "spec": spec}
            custom.create_namespaced_custom_object(GROUP, VERSION, namespace, PLURAL, body)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            current = custom.list_namespaced_custom_object(GROUP, VERSION, namespace, PLURAL)["items"]
            failures = [o for o in current if o["spec"].get("runId") == run_id and
                        o.get("status", {}).get("phase") == "rejected"]
            if failures:
                raise RuntimeError(f"Replay {run_id} failed: {failures[0].get('status')}")
            try:
                result = core.read_namespaced_config_map("wg-result-"+run_id, namespace)
                break
            except client.exceptions.ApiException as exc:
                if exc.status != 404: raise
            time.sleep(2)
        else:
            raise TimeoutError(f"Replay {run_id} still active; inspect the namespace before retrying")
        data = json.loads(result.data["result.json"])
        store.save_record(policy, seed, {"jobs": [asdict(j) for j in jobs], "w_max": w_max,
                          "objective": objective, "cluster_run_id": run_id, "source": "cluster",
                          "owner": owner}, data)
        rows.append((policy, data["metrics"]))
    (output/"comparison.csv").write_text(comparison_csv(rows), encoding="utf-8")
    (output/"summary.md").write_text(summary(rows, policies[0]), encoding="utf-8")
    return rows

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--namespace", default="waitguard")
    p.add_argument("--image", required=True)
    p.add_argument("--command", nargs="+", required=True)
    p.add_argument("--policies", nargs="+", default=["kubernetes", "fifo", "waitguard"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--trace")
    p.add_argument("--output", default="results/cluster")
    p.add_argument("--w-max", type=float, default=300)
    p.add_argument("--guard-off", action="store_true")
    p.add_argument("--objective", choices=["efficiency", "fairness"], default="efficiency")
    a = p.parse_args()
    jobs = load_trace(a.trace) if a.trace else synthetic(a.seed, count=5)
    replay(jobs, a.policies, a.namespace, a.image, a.command, a.seed, a.output,
           None if a.guard_off else a.w_max, a.objective)

if __name__ == "__main__":
    main()
