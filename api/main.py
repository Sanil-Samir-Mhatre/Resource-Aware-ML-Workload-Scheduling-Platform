"""FastAPI control endpoints and live WebSocket snapshots."""
import asyncio
import json
import uuid
import os
import hmac
from contextvars import ContextVar
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import Response
from api.service import Session
from core.policies import LABELS
from metrics.compute import DIRECTION
from metrics.storage import comparison_csv, summary, segment_summary

owner_context = ContextVar("owner", default="local")
sessions = {}
tasks = {}

class SessionRegistry:
    def current(self):
        owner = owner_context.get()
        if owner not in sessions:
            sessions[owner] = Session(owner=owner)
            sessions[owner].reset()
        return sessions[owner]

    def __getattr__(self, name):
        return getattr(self.current(), name)

session = SessionRegistry()

def authenticate(header):
    tokens = json.loads(os.environ.get("WAITGUARD_TOKENS", "{}"))
    if not tokens:
        return "local"
    supplied = header.removeprefix("Bearer ") if header.startswith("Bearer ") else ""
    for token, owner in tokens.items():
        if supplied and hmac.compare_digest(supplied, token):
            return owner
    return None

@asynccontextmanager
async def lifespan(app):
    sessions.clear()
    session.current()
    async def clock():
        credits = {}
        while True:
            await asyncio.sleep(.1)
            for owner, current in list(sessions.items()):
                if current.running and current.comparison:
                    credits[owner] = credits.get(owner, 0) + current.speed * .1
                    duration = current.config["round_seconds"]
                    while credits[owner] >= duration and current.running:
                        current.step()
                        credits[owner] -= duration
                else:
                    credits[owner] = 0
    task = asyncio.create_task(clock())
    yield
    task.cancel()

app = FastAPI(title="WaitGuard scheduling laboratory", lifespan=lifespan)

@app.middleware("http")
async def scope_requests(request: Request, next_call):
    owner = authenticate(request.headers.get("authorization", ""))
    if owner is None:
        return Response("Unauthorized", status_code=401)
    token = owner_context.set(owner)
    try:
        return await next_call(request)
    finally:
        owner_context.reset(token)

def call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@app.get("/policies")
def policies():
    return {k: {"name": v[0], "fidelity": v[1]} for k,v in LABELS.items()}

@app.post("/reset")
async def reset(config: dict):
    return call(session.reset, **config)

@app.post("/start")
async def start(options: dict = {}):
    speed = float(options.get("speed", 1))
    if not 1 <= speed <= 1000:
        raise HTTPException(400, "Speed must be 1 to 1000")
    session.speed = speed
    session.running = bool(session.comparison and not session.comparison.done)
    return session.snapshot()

@app.post("/pause")
async def pause():
    session.running = False
    return session.snapshot()

@app.post("/switch")
async def switch(body: dict):
    return call(session.switch, body.get("scheduler", ""))

@app.post("/large")
async def large():
    return call(session.add_large)

@app.get("/state")
async def state():
    return session.snapshot()

@app.get("/metrics")
async def prometheus_metrics():
    lines = []
    if session.comparison:
        for i, run in enumerate(session.comparison.runs):
            for name, value in run.snapshot()["metrics"].items():
                lines.append(f'waitguard_{name}{{scheduler="{run.name}",lane="{i}"}} {float(value)}')
    return Response("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

@app.post("/save")
async def save():
    return {"ids": call(session.save)}

@app.get("/runs")
def runs():
    return [r for r in session.store.list() if r["config"].get("owner", "local") == session.owner]

@app.get("/runs/{run_id}")
def run_detail(run_id: int):
    try:
        record = session.store.get(run_id)
        if record["config"].get("owner", "local") != session.owner:
            raise KeyError(run_id)
        return record
    except KeyError:
        raise HTTPException(404, "Run not found")

@app.post("/jobs")
async def submit_job(body: dict):
    return call(session.submit, body)

@app.get("/jobs")
async def list_jobs():
    if not session.comparison:
        return []
    return [run.snapshot()["jobs"] for run in session.comparison.runs]

@app.get("/jobs/{job_id}")
async def job_history(job_id: str):
    if not session.comparison or any(job_id not in r.states for r in session.comparison.runs):
        raise HTTPException(404, "Job not found")
    return [dict(scheduler=r.name, job=next(j for j in r.snapshot()["jobs"] if j["id"] == job_id),
                 events=[e for e in r.events if e["job"] == job_id],
                 decisions=[dict(time=d["time"], reason=d["reasons"].get(job_id))
                            for d in r.decisions if job_id in d["reasons"]])
            for r in session.comparison.runs]

@app.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    return call(session.cancel, job_id)

@app.get("/export/{kind}")
def export(kind: str):
    if session.mode == "switch":
        segments = session.snapshot()["runs"][0]["segments"]
        if kind == "csv":
            return Response(comparison_csv([(f"{s['scheduler']} {s['start']}-{s['end']}", s["metrics"])
                                             for s in segments]), media_type="text/csv")
        if kind == "summary":
            return Response(segment_summary(segments), media_type="text/markdown")
        raise HTTPException(404, "Unknown export")
    rows = [(r.name, r.snapshot()["metrics"]) for r in session.comparison.runs]
    if kind == "csv":
        return Response(comparison_csv(rows), media_type="text/csv")
    if kind == "summary":
        return Response(summary(rows, rows[0][0]), media_type="text/markdown")
    raise HTTPException(404, "Unknown export")

def launch(kind, function):
    task_id = uuid.uuid4().hex
    path = Path("results") / kind / task_id
    tasks[task_id] = {"kind": kind, "status": "running", "path": str(path), "message": "Starting",
                      "owner": session.owner}
    async def work():
        try:
            result = await asyncio.to_thread(function, path, tasks[task_id])
            tasks[task_id].update(status="complete", result=result)
        except Exception as exc:
            tasks[task_id].update(status="failed", message=str(exc))
    asyncio.create_task(work())
    return {"id": task_id}

@app.post("/report")
async def report():
    from experiments.report import report as make_report
    from core.models import Node
    if not session.comparison or session.mode != "side" or session.workload.get("trace") is not None:
        raise HTTPException(400, "Reports require a side-by-side synthetic workload")
    config, workload = dict(session.config), dict(session.workload)
    def run(path, status):
        make_report(list(range(workload["seed"], workload["seed"] + 10)), config["policies"], path,
            w_max=config["w_max"], objective=config["objective"],
            nodes=[Node(**n) for n in config["nodes"]], count=workload["count"],
            arrival_rate=workload["arrival_rate"], round_seconds=config["round_seconds"],
            max_active=config["max_active"], checkpoint_seconds=config["checkpoint_seconds"],
            large=workload["large"], source=workload["source"], assumed_memory=workload["assumed_memory"],
            owner=config["owner"])
        return {"files": ["summary.csv", "seeds.csv"]}
    return launch("report", run)

@app.post("/cluster/replay")
async def cluster_replay(body: dict):
    from controller.replay import replay
    from core.models import Job
    from sim.workloads import synthetic
    allowed = json.loads(os.environ.get("WAITGUARD_CLUSTER_OWNERS", '["local"]'))
    if session.owner not in allowed:
        raise HTTPException(403, "Cluster replay is restricted to configured operators")
    if any(t["kind"] == "cluster" and t["status"] == "running" for t in tasks.values()):
        raise HTTPException(409, "A cluster replay is already running")
    try:
        jobs = [Job(**j) for j in body["trace"]] if "trace" in body else synthetic(
            body.get("seed", 0), body.get("count", 5), body.get("arrival_rate", .15))
        policies = body["policies"]
        if not policies or any(p not in LABELS for p in policies):
            raise ValueError("Invalid policies")
        image, command = body["image"], body["command"]
        if not image or not isinstance(command, list) or not command:
            raise ValueError("Image and command are required")
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(400, str(exc))
    def run(path, status):
        return replay(jobs, policies, body.get("namespace", "waitguard"), image, command,
                      body.get("seed", 0), path, body.get("w_max", 300),
                      body.get("objective", "efficiency"), owner=session.owner,
                      progress=lambda msg: status.update(message=msg))
    return launch("cluster", run)

@app.get("/tasks/{task_id}")
async def task_status(task_id: str):
    if task_id not in tasks or tasks[task_id]["owner"] != session.owner:
        raise HTTPException(404, "Unknown task")
    return tasks[task_id]

@app.get("/tasks/{task_id}/files/{filename}")
async def task_file(task_id: str, filename: str):
    if task_id not in tasks or tasks[task_id]["owner"] != session.owner or filename not in ("summary.csv", "seeds.csv", "comparison.csv", "summary.md"):
        raise HTTPException(404, "Unknown file")
    path = Path(tasks[task_id]["path"]) / filename
    if tasks[task_id]["status"] != "complete" or not path.exists():
        raise HTTPException(404, "File not available")
    return Response(path.read_text(encoding="utf-8"), media_type="text/plain")

@app.websocket("/stream")
async def stream(ws: WebSocket):
    owner = authenticate(ws.headers.get("authorization", ""))
    if owner is None:
        await ws.close(code=1008)
        return
    token = owner_context.set(owner)
    await ws.accept()
    try:
        while True:
            await ws.send_json(session.snapshot())
            await asyncio.sleep(.5)
    except WebSocketDisconnect:
        pass
    finally:
        owner_context.reset(token)
