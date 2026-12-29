"""Kubernetes adapter. Requires a dedicated GPU pool and a shared PVC.

The API client is injected so manifest construction can be tested offline.
"""
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from core.models import Job, Node, State, inventory, validate_job
from core.policies import make_policy
from jobsdk.checkpoint import atomic_json
from metrics.compute import compute

GROUP, VERSION, PLURAL = "waitguard.example.org", "v1alpha1", "mljobs"
TERMINAL = {"Succeeded", "Failed"}

def pod_manifest(name, job_name, uid, rank, spec, node=None, allowed_nodes=None, pvc="waitguard-data", generation=0):
    env = {"MLJOB_ID": uid, "MLJOB_RANK": str(rank), "MLJOB_ROOT": "/checkpoints",
           "MLJOB_ITERATIONS": str(spec["iterations"]), "MLJOB_WORLD_SIZE": str(spec["gpus"]),
           "RANK": str(rank), "WORLD_SIZE": str(spec["gpus"]), "LOCAL_RANK": "0",
           "MLJOB_GENERATION": str(generation)}
    if spec["gpus"] > 1:
        env.update(MASTER_ADDR=job_name + "-rdzv", MASTER_PORT="29500")
    pod = {"apiVersion": "v1", "kind": "Pod",
           "metadata": {"name": name, "labels": {"app": "waitguard-job", "mljob": job_name, "rank": str(rank)}},
           "spec": {"restartPolicy": "Never", "terminationGracePeriodSeconds": 120,
                    "automountServiceAccountToken": False,
                    "securityContext": {"runAsNonRoot": True, "runAsUser": 1000,
                                        "runAsGroup": 1000, "fsGroup": 1000},
                    "containers": [{"name": "training", "image": spec["image"],
                       "command": spec["command"], "env": [{"name": k, "value": v} for k,v in env.items()],
                       "securityContext": {"allowPrivilegeEscalation": False,
                                           "capabilities": {"drop": ["ALL"]}},
                       "resources": {"requests": {"nvidia.com/gpu": "1", "cpu": "100m", "memory": "256Mi"},
                                     "limits": {"nvidia.com/gpu": "1", "cpu": "2", "memory": "4Gi"}},
                       "volumeMounts": [{"name": "data", "mountPath": "/checkpoints", "subPath": uid}]}],
                    "volumes": [{"name": "data", "persistentVolumeClaim": {"claimName": pvc}}]}}
    names = [node] if node else allowed_nodes
    if names:
        pod["spec"]["affinity"] = {"nodeAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": {
            "nodeSelectorTerms": [{"matchFields": [{"key": "metadata.name", "operator": "In", "values": [n]}]}
                                  for n in names]}}}
    return pod

class Runtime:
    def __init__(self, core, custom, namespace, nodes, root, round_seconds=30, pvc="waitguard-data"):
        self.core, self.custom, self.ns = core, custom, namespace
        self.nodes, self.gpus = nodes, inventory(nodes)
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.round = round_seconds
        self.pvc = pvc
        self.path = self.root / "controller.json"
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {
            "epoch": time.time(), "last_poll": 0, "last_round": -1, "jobs": {}, "events": [],
            "preemptions": 0, "checkpoint_time": 0, "decision_seconds": 0, "published": []}
        self.data.setdefault("run_epochs", {})
        self.data.setdefault("run_counters", {})

    def save(self):
        atomic_json(self.path, self.data)

    def pod_list(self):
        return self.core.list_namespaced_pod(self.ns, label_selector="app=waitguard-job").items

    def poll(self):
        now = time.time() - self.data["epoch"]
        previous = self.data["last_poll"]
        objects = self.custom.list_namespaced_custom_object(GROUP, VERSION, self.ns, PLURAL)["items"]
        pods = self.pod_list()
        by_job = {}
        for pod in pods:
            by_job.setdefault(pod.metadata.labels["mljob"], []).append(pod)
        for obj in objects:
            name, spec = obj["metadata"]["name"], obj["spec"]
            if name not in self.data["jobs"]:
                allowed = json.loads(os.environ.get("WAITGUARD_IMAGES", "[]"))
                try:
                    if spec["image"] not in allowed:
                        raise ValueError("Image is not in WAITGUARD_IMAGES")
                    probe = Job(name, 0, float(spec["iterations"]), int(spec["gpus"]),
                                float(spec["memory"]), spec["throughput"])
                    validate_job(probe, self.nodes)
                    if spec["policy"] == "kubernetes" and probe.gpus != 1:
                        raise ValueError("Real default-scheduler replay requires single-GPU jobs")
                except (ValueError, KeyError, TypeError) as exc:
                    self.custom.patch_namespaced_custom_object_status(GROUP, VERSION, self.ns, PLURAL,
                        name, {"status": {"phase": "rejected", "message": str(exc)}})
                    continue
                run_id = spec.get("runId", name)
                if run_id not in self.data["run_epochs"]:
                    self.data["run_epochs"][run_id] = now
                    self.data["run_counters"][run_id] = [self.data["preemptions"],
                        self.data["checkpoint_time"], self.data["decision_seconds"]]
                arrival = self.data["run_epochs"][run_id] + float(spec.get("arrivalSeconds", 0))
                job = Job(name, arrival, float(spec["iterations"]), int(spec["gpus"]),
                          float(spec["memory"]), spec["throughput"])
                validate_job(job, self.nodes)
                uid = obj["metadata"]["uid"]
                (self.root / uid).mkdir(exist_ok=True)
                self.data["jobs"][name] = dict(job=asdict(job), uid=uid, spec=spec, phase="waiting",
                     admitted=None, last_end=None, received={}, node=None, generation=0,
                     stopping=False, finish=None, remaining=job.iterations, urgent_since=None)
        records = self.data["jobs"]
        for name, rec in records.items():
            prefix = f"{name}-{rec['generation']}-"
            group = [p for p in by_job.get(name, []) if p.metadata.name.startswith(prefix)]
            if rec.get("oom_handled_generation") == rec["generation"] and not rec["stopping"]:
                group = []
            if rec["finish"] is not None:
                continue
            # Recover a partially created rank group after an API or controller failure.
            if rec.get("slots") and not rec["stopping"]:
                names = {p.metadata.name for p in group}
                for rank in range(rec["job"]["gpus"]):
                    pod_name = f"{name}-{rec['generation']}-{rank}"
                    if pod_name not in names:
                        body = pod_manifest(pod_name, name, rec["uid"], rank, rec["spec"],
                                            rec["node"], None, self.pvc, rec["generation"])
                        self.core.create_namespaced_pod(self.ns, body)
            live = [p for p in group if p.status.phase not in TERMINAL]
            dt = max(0, now - previous) if previous else 0
            phase = rec["phase"]
            running = bool(live) and all(p.status.phase == "Running" for p in live) and len(live) == rec["job"]["gpus"]
            if rec["admitted"] is not None and dt:
                kind = "checkpointing" if rec["stopping"] else "running" if running else "waiting"
                gpu_type = None
                if running:
                    actual = live[0].spec.node_name
                    gpu_type = next((n.gpu_type for n in self.nodes if n.id == actual), None)
                self.data["events"].append(dict(job=name, state=kind, start=previous, end=now,
                    gpu_type=gpu_type, gpus=rec["job"]["gpus"], scheduler=rec["spec"]["policy"]))
                if kind == "running":
                    rec["last_end"] = now
                    rec["urgent_since"] = None
                    if gpu_type:
                        rec["received"][gpu_type] = rec["received"].get(gpu_type, 0) + dt
                if kind == "checkpointing":
                    self.data["checkpoint_time"] += dt
            directory = self.root / rec["uid"] / rec["uid"]
            progress = directory / "progress.json"
            if progress.exists():
                rec["remaining"] = max(0, rec["job"]["iterations"] - json.loads(progress.read_text())["iteration"])
            done_files = [directory / f"rank-{i}.done" for i in range(rec["job"]["gpus"])]
            failed = [p for p in group if p.status.phase == "Failed"]
            host_oom = any(getattr(getattr(c.state, "terminated", None), "reason", "") == "OOMKilled"
                      for p in failed for c in (p.status.container_statuses or []))
            gpu_oom = (directory / f"oom-{rec['generation']}.json").exists()
            oom = host_oom or gpu_oom
            if rec.get("oom_handled_generation") == rec["generation"]:
                oom = False
            if all(p.exists() for p in done_files) and not live:
                rec["finish"], rec["phase"], rec["remaining"] = now, "completed", 0
            elif oom and not rec["stopping"]:
                rec["oom_count"] = rec.get("oom_count", 0) + 1
                rec["oom_handled_generation"] = rec["generation"]
                candidate = failed[0] if failed else live[0] if live else None
                failed_node = (candidate.spec.node_name if candidate else None) or rec["node"]
                current = next((n.memory for n in self.nodes if n.id == failed_node), 0)
                larger = sorted({n.memory for n in self.nodes if n.memory > current
                    and n.count >= rec["job"]["gpus"] and rec["job"]["throughput"].get(n.gpu_type, 0) > 0})
                if host_oom or rec["spec"]["policy"] == "kubernetes" or rec["oom_count"] >= 2 or not larger:
                    rec["phase"], rec["finish"] = "failed", now
                else:
                    rec["job"]["memory"] = max(rec["job"]["memory"], current / 1.10 + .0001)
                    rec["stopping"], rec["retry_oom"] = True, True
                for p in live:
                    self.core.delete_namespaced_pod(p.metadata.name, self.ns, grace_period_seconds=120)
            elif any(p.status.phase in ("Failed", "Succeeded") for p in group) and not live and not rec["stopping"]:
                rec["phase"] = "failed"
                rec["finish"] = now
            elif rec["stopping"] and not live:
                metas = [directory / f"rank-{i}.json" for i in range(rec["job"]["gpus"])]
                if rec.pop("retry_oom", False):
                    rec["stopping"], rec["node"], rec["slots"], rec["phase"] = False, None, [], "waiting"
                elif not all(p.exists() and p.stat().st_mtime >= rec.get("stop_time", 0) for p in metas):
                    rec["phase"], rec["finish"] = "failed", now
                else:
                    rec["stopping"], rec["node"], rec["slots"], rec["phase"] = False, None, [], "waiting"
            elif running:
                rec["phase"] = "running"
            self.patch_status(name, rec)
        # Wait for all requested stops to finish before making a new allocation.
        if any(r["stopping"] for r in records.values()):
            self.data["last_poll"] = now; self.save(); return
        active = [r for r in records.values() if r["finish"] is None and r["job"]["arrival"] <= now]
        policies = {r["spec"]["policy"] for r in active}
        if len(policies) > 1:
            raise ValueError("One scheduler per namespace at a time")
        round_id = int(now // self.round)
        if active and round_id != self.data["last_round"]:
            policy = next(iter(policies))
            limit = int(os.environ.get("MAX_ACTIVE", "100"))
            admitted = sum(r["admitted"] is not None for r in active)
            for rec in sorted(active, key=lambda r: (r["job"]["arrival"], r["job"]["id"])):
                if rec["admitted"] is None and admitted < limit:
                    rec["admitted"] = now; admitted += 1
            states = []
            for r in active:
                if r["admitted"] is None: continue
                state = State(Job(**r["job"]), r["remaining"], r["admitted"],
                              r["last_end"], r["urgent_since"], dict(r["received"]))
                if r.get("slots"):
                    keys = {tuple(slot) for slot in r["slots"]}
                    state.placement = tuple(g for g in self.gpus if (g.node, g.index) in keys)
                states.append(state)
            started = time.perf_counter()
            if policy == "kubernetes":
                placements = {s.job.id: () for s in states}
            else:
                guard = active[0]["spec"].get("wMax", 300)
                objective = active[0]["spec"].get("objective", "efficiency")
                # Keep pending rank groups reserved until all ranks have started.
                locked = {}
                for s in states:
                    live = [p for p in by_job.get(s.job.id, []) if p.status.phase not in TERMINAL]
                    if s.placement and (len(live) < s.job.gpus or
                                        any(p.status.phase != "Running" for p in live)):
                        locked[s.job.id] = s.placement
                reserved = {g for group in locked.values() for g in group}
                available = tuple(g for g in self.gpus if g not in reserved)
                candidates = [s for s in states if s.job.id not in locked]
                placements = make_policy(policy, guard, objective).schedule(candidates, available, now)
                placements.update(locked)
            self.data["decision_seconds"] += time.perf_counter() - started
            for s in states:
                name, r = s.job.id, records[s.job.id]
                target = placements.get(name, ())
                node = target[0].node if target else None
                group = by_job.get(name, [])
                live = [p for p in group if p.status.phase not in TERMINAL]
                if policy == "kubernetes":
                    if not group:
                        # The default scheduler sees GPU capacity, not model profiles.
                        allowed = [n.id for n in self.nodes if n.count >= s.job.gpus]
                        self.create(r, None, allowed)
                    continue
                r["urgent_since"] = s.urgent_since
                slots = [[g.node, g.index] for g in target]
                if live and (r.get("slots") or []) != slots:
                    r["stopping"], r["phase"] = True, "checkpointing"
                    r["stop_time"] = time.time()
                    self.save()
                    self.data["preemptions"] += 1
                    for p in live:
                        self.core.delete_namespaced_pod(p.metadata.name, self.ns, grace_period_seconds=120)
                elif not live and node:
                    r["node"] = node
                    r["slots"] = slots
                    self.create(r, node, None)
            self.data["last_round"] = round_id
        self.data["last_poll"] = now
        self.publish(records, now)
        self.save()

    def create(self, rec, node, allowed):
        rec["generation"] += 1
        self.save()
        if rec["job"]["gpus"] > 1:
            name = rec["job"]["id"]
            service = {"apiVersion": "v1", "kind": "Service", "metadata": {"name": name + "-rdzv"},
                "spec": {"clusterIP": "None", "publishNotReadyAddresses": True,
                         "selector": {"mljob": name, "rank": "0"},
                         "ports": [{"port": 29500, "targetPort": 29500}]}}
            try:
                self.core.create_namespaced_service(self.ns, service)
            except Exception as exc:
                if getattr(exc, "status", None) != 409:
                    raise
        for rank in range(rec["job"]["gpus"]):
            name = f"{rec['job']['id']}-{rec['generation']}-{rank}"
            body = pod_manifest(name, rec["job"]["id"], rec["uid"], rank, rec["spec"],
                                node, allowed, self.pvc, rec["generation"])
            self.core.create_namespaced_pod(self.ns, body)

    def patch_status(self, name, rec):
        self.custom.patch_namespaced_custom_object_status(GROUP, VERSION, self.ns, PLURAL, name,
            {"status": {"phase": rec["phase"], "remaining": rec["remaining"]}})

    def publish(self, records, now):
        live_jobs = {p.metadata.labels.get("mljob") for p in self.pod_list()
                     if p.status.phase not in TERMINAL}
        groups = {}
        for r in records.values():
            run_id = r["spec"].get("runId")
            if run_id: groups.setdefault(run_id, []).append(r)
        for run_id, group in groups.items():
            if len(group) < group[0]["spec"].get("expectedJobs", 1):
                continue
            if any(r["job"]["id"] in live_jobs for r in group):
                continue
            if run_id in self.data["published"] or not all(r["finish"] is not None for r in group):
                continue
            # Replay creates all jobs before the next polling cycle.
            states = {r["job"]["id"]: State(Job(**r["job"]), r["remaining"], r["admitted"],
                      r["last_end"], r["urgent_since"], r["received"], finish=r["finish"],
                      failed=r["phase"] == "failed") for r in group}
            counters = self.data["run_counters"].get(run_id, [0, 0, 0])
            view = SimpleNamespace(now=now, states=states, gpus=self.gpus,
                events=[e for e in self.data["events"] if e["job"] in states],
                config={"w_max": group[0]["spec"].get("wMax", 300)}, done=True,
                preemptions=self.data["preemptions"]-counters[0],
                checkpoint_time=self.data["checkpoint_time"]-counters[1],
                decision_seconds=self.data["decision_seconds"]-counters[2])
            view.oom_failures = sum(r.get("oom_count", 0) for r in group)
            payload = dict(metrics=compute(view), events=view.events, scheduler=group[0]["spec"]["policy"],
                           jobs=[r["job"] for r in group], failed=sum(r["phase"] == "failed" for r in group))
            body = {"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": "wg-result-"+run_id},
                    "data": {"result.json": json.dumps(payload)}}
            self.core.create_namespaced_config_map(self.ns, body)
            self.data["published"].append(run_id)
