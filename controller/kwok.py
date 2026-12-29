"""Explicitly simulated execution on configured KWOK nodes only."""
import json
import time
from jobsdk.checkpoint import atomic_json

def tick(runtime):
    pods = runtime.pod_list()
    objects = runtime.custom.list_namespaced_custom_object(
        "waitguard.example.org", "v1alpha1", runtime.ns, "mljobs")["items"]
    specs = {o["metadata"]["name"]: o for o in objects}
    for node in runtime.nodes:
        actual = runtime.core.read_node(node.id)
        if (actual.metadata.labels or {}).get("kwok.x-k8s.io/node") != "fake":
            raise RuntimeError("KWOK emulation requires nodes labelled kwok.x-k8s.io/node=fake")
    groups = {}
    for pod in pods:
        groups.setdefault(pod.metadata.labels["mljob"], []).append(pod)
    for name, group in groups.items():
        obj = specs.get(name)
        if not obj:
            continue
        uid = obj["metadata"]["uid"]
        spec = obj["spec"]
        directory = runtime.root / uid / uid
        directory.mkdir(parents=True, exist_ok=True)
        progress = directory / "progress.json"
        data = json.loads(progress.read_text()) if progress.exists() else {"iteration": 0}
        now = time.time()
        allowed = {n.id: n for n in runtime.nodes}
        running = [p for p in group if p.spec.node_name in allowed and
                   not p.metadata.deletion_timestamp and p.status.phase not in ("Failed", "Succeeded")]
        if len(running) == spec["gpus"]:
            node = allowed[running[0].spec.node_name]
            dt = max(0, now - data.get("updated", now))
            data["iteration"] = min(spec["iterations"], data["iteration"] +
                                    dt * spec["throughput"].get(node.gpu_type, 0))
        data["updated"] = now
        atomic_json(progress, data)
        for pod in group:
            if pod.spec.node_name not in allowed:
                continue
            rank = int(pod.metadata.name.rsplit("-", 1)[-1])
            if pod.metadata.deletion_timestamp or data["iteration"] >= spec["iterations"]:
                checkpoint = directory / f"rank-{rank}.checkpoint"
                checkpoint.write_text("KWOK simulated checkpoint", encoding="utf-8")
                atomic_json(directory / f"rank-{rank}.json",
                            {"iteration": data["iteration"], "checkpoint": str(checkpoint)})
                if pod.metadata.deletion_timestamp:
                    runtime.core.delete_namespaced_pod(pod.metadata.name, runtime.ns,
                                                       grace_period_seconds=0)
                else:
                    atomic_json(directory / f"rank-{rank}.done", {"iteration": data["iteration"]})
                    runtime.core.patch_namespaced_pod_status(pod.metadata.name, runtime.ns,
                                                              {"status": {"phase": "Succeeded"}})
            elif pod.status.phase == "Pending":
                runtime.core.patch_namespaced_pod_status(pod.metadata.name, runtime.ns,
                                                          {"status": {"phase": "Running"}})
