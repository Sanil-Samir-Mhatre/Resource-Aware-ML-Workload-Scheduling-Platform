"""Streamlit client for the local FastAPI service."""
import json
import os
import urllib.request
import urllib.error
import altair as alt
import pandas as pd
import streamlit as st
from core.policies import LABELS
from metrics.compute import DIRECTION, change
from metrics.storage import comparison_csv, summary, segment_summary

st.set_page_config(page_title="WaitGuard laboratory", layout="wide")
st.title("Resource-aware scheduling laboratory")
st.caption("Simulated GPU scheduling · live values are so far")
API_URL = os.environ.get("WAITGUARD_API_URL", "http://127.0.0.1:8000").rstrip("/")

def api(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(API_URL + path, data=data,
                                 headers={"Content-Type": "application/json", **auth_headers()})
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            return json.load(response)
    except (urllib.error.URLError, TimeoutError) as exc:
        st.error(f"API request failed: {exc}")
        return None

def auth_headers():
    token = st.session_state.get("api_token") or os.environ.get("WAITGUARD_TOKEN", "")
    return {"Authorization": "Bearer " + token} if token else {}

names = {k: f"{v[0]} · {v[1]}" for k,v in LABELS.items()}

@st.fragment(run_every="2s")
def task_panel(key):
    task_id = st.session_state.get(key)
    if not task_id:
        return
    status = api(f"/tasks/{task_id}")
    if not status:
        return
    st.write(f"{status['status']} · {status['message']}")
    if status["status"] == "complete":
        for filename in status["result"].get("files", []) if isinstance(status["result"], dict) else ["comparison.csv", "summary.md"]:
            try:
                req = urllib.request.Request(f"{API_URL}/tasks/{task_id}/files/{filename}",
                                             headers=auth_headers())
                with urllib.request.urlopen(req) as response:
                    content = response.read()
                st.download_button(f"Download {filename}", content, filename, key=f"{key}-{filename}")
            except urllib.error.URLError as exc:
                st.error(str(exc))

with st.sidebar:
    with st.expander("API access"):
        st.text_input("Access token if configured", type="password", key="api_token")
    st.header("Experiment")
    mode = st.radio("Mode", ["side", "switch", "cluster"], format_func=lambda x:
                    {"side":"Side by side", "switch":"Switch demo", "cluster":"Real cluster replay"}[x])
    if mode == "cluster":
        st.info("Requires a provisioned operator, GPU nodes and an allowlisted training image.")
        policies = st.multiselect("Replay schedulers", list(names), default=["kubernetes","waitguard"],
                                   format_func=lambda k: names[k].replace("Approximation", "Real"))
        namespace = st.text_input("Operator namespace", "waitguard")
        image = st.text_input("Training image")
        command = st.text_input("Command (JSON array)", '["python","-m","jobsdk.example"]')
        cluster_objective = st.selectbox("WaitGuard base policy", ["efficiency", "fairness"])
        cluster_guard = st.checkbox("Enable waiting limit", True)
        cluster_w = st.number_input("W_max (seconds)", min_value=0, value=300)
        seed = st.number_input("Seed", min_value=0, value=0)
        trace = st.file_uploader("Workload trace (JSON)", type=["json"])
        if st.button("Start sequential cluster replay", disabled=not (image and trace and policies)):
            try:
                task = api("/cluster/replay", dict(policies=policies, namespace=namespace,
                    image=image, command=json.loads(command), seed=int(seed), trace=json.load(trace),
                    w_max=cluster_w if cluster_guard else None, objective=cluster_objective))
                if task: st.session_state["cluster_task"] = task["id"]
            except (ValueError, TypeError) as exc:
                st.error(str(exc))
        task_panel("cluster_task")
        st.stop()
    if mode == "side":
        policies = st.multiselect("Schedulers", list(names), default=["efficiency", "waitguard"],
                                 format_func=names.get, max_selections=4)
    else:
        policies = [st.selectbox("Initial scheduler", list(names), index=6, format_func=names.get)]
    if mode != "cluster":
        objective = st.selectbox("WaitGuard base policy", ["efficiency", "fairness"])
    round_seconds = st.number_input("Round length (seconds)", min_value=1, max_value=3600, value=30)
    max_active = st.number_input("Maximum active jobs", min_value=1, max_value=1000, value=100)
    guard = st.checkbox("Enable waiting limit", True)
    w_max = st.slider("W_max (rounds)", 0, 40, 10) * round_seconds if guard else None
    rate = st.slider("Arrivals per second", .01, 1.0, .15)
    seed = st.number_input("Seed", min_value=0, value=0, step=1)
    count = st.number_input("Job count", min_value=1, max_value=200, value=30)
    source = st.radio("Workload", ["Seeded synthetic", "Starvation example", "Gavel published throughput", "JSON trace"])
    upload = st.file_uploader("Job trace", type=["json"]) if source == "JSON trace" else None
    assumed_memory = st.number_input("Assumed job memory (GiB)", min_value=0.1, value=8.0) if source == "Gavel published throughput" else 8.0
    if source == "Gavel published throughput":
        st.caption("Published solo throughput. Job memory and lengths are assumed for simulation.")
    default_layout = [
        dict(id="fast-0", gpu_type="fast", count=2, memory=40),
        dict(id="slow-0", gpu_type="slow", count=2, memory=16)]
    if source == "Gavel published throughput":
        from profiler.published import gavel_nodes
        default_layout = [vars(n) for n in gavel_nodes()]
    layout = st.text_area("Cluster layout (JSON)", json.dumps(default_layout, indent=2),
                          height=180, key="layout-" + source)
    checkpoint = st.number_input("Checkpoint cost (seconds)", min_value=0.0, value=0.0)
    speed = st.slider("Simulation speed", 1, 1000, 300)
    if st.button("Reset with configuration", type="primary"):
        try:
            if mode == "side" and not 2 <= len(policies) <= 4:
                raise ValueError("Select two to four schedulers")
            trace = json.load(upload) if upload else None
            if source == "Starvation example":
                from dataclasses import asdict
                from sim.workloads import starvation_workload
                trace = [asdict(j) for j in starvation_workload()]
            if source == "JSON trace" and trace is None:
                raise ValueError("Upload a JSON trace first")
            api("/reset", dict(policies=policies, mode=mode, seed=int(seed), count=int(count),
                arrival_rate=rate, nodes=json.loads(layout), w_max=w_max, objective=objective,
                checkpoint_seconds=checkpoint, trace=trace,
                round_seconds=round_seconds, max_active=max_active,
                source="gavel" if source == "Gavel published throughput" else "synthetic",
                assumed_memory=assumed_memory))
        except (ValueError, TypeError) as exc:
            st.error(str(exc))
    a,b = st.columns(2)
    if a.button("Start"):
        api("/start", {"speed": speed})
    if b.button("Pause"):
        api("/pause", {})
    if st.button("Add a large job"):
        api("/large", {})
    st.caption("The added large job uses illustrative synthetic throughput.")
    if mode == "switch":
        target = st.selectbox("Switch to", list(names), format_func=names.get)
        if st.button("Apply at next boundary"):
            api("/switch", {"scheduler": target})
    if st.button("Save run records"):
        result = api("/save", {})
        if result: st.success(f"Saved {result['ids']}")
    if mode == "side" and st.button("Run 10-seed report on initial configuration"):
        task = api("/report", {})
        if task: st.session_state["report_task"] = task["id"]
    task_panel("report_task")

def switch_rules(chart, switches):
    if not switches:
        return chart
    rules = alt.Chart(pd.DataFrame(switches)).mark_rule(color="orange", strokeDash=[5, 3]).encode(
        x="time:Q", tooltip=["time", "previous", "scheduler"])
    return chart + rules

@st.fragment(run_every="1s")
def live():
    data = api("/state")
    if not data or not data["runs"]:
        st.info("Reset an experiment to begin.")
        return
    runs = data["runs"]
    ours = base = None
    st.write("Running" if data["running"] else "Paused or complete")
    if data["mode"] == "switch":
        st.warning("Switch segments are not directly comparable. Each begins with a different cluster state.")
    elif any(r["scheduler"] == "waitguard" for r in runs):
        ours = next(r for r in runs if r["scheduler"] == "waitguard")
        baselines = [r for r in runs if r["scheduler"] != "waitguard"]
        if baselines:
            base = st.selectbox("Headline baseline", baselines, format_func=lambda r: names[r["scheduler"]])
            columns = st.columns(4)
            for col, key in zip(columns, ("avg_completion", "max_wait", "starved", "utilisation")):
                a,b = ours["metrics"][key], base["metrics"][key]
                c = change(a,b,DIRECTION[key])
                with col:
                    st.metric(key.replace("_"," ").title(), f"{a:.3f}",
                        f"{c['value']:+.2f}{'%' if c['unit']=='%' else ' difference'} · {c['verdict']}",
                        delta_color="inverse" if DIRECTION[key] == "lower" else "normal")
                    st.caption(f"Baseline {b:.3f} · {DIRECTION[key]} is better")
    for run in runs:
        st.subheader(names[run["scheduler"]])
        m = run["metrics"]
        st.caption(f"Time {run['time']:.1f}s · {m['unfinished']} unfinished · completion averages use finished jobs only")
        if run.get("segments"):
            st.dataframe(pd.DataFrame([{**{"start":s["start"],"end":s["end"],"scheduler":s["scheduler"]},
                                         **s["metrics"]} for s in run["segments"]]))
        if run["decisions"]:
            decision = run["decisions"][-1]
            with st.expander("Latest scheduling decisions"):
                st.dataframe(pd.DataFrame([dict(job=k, reason=v,
                    GPUs=", ".join(decision["placements"].get(k, [])))
                    for k,v in decision["reasons"].items()]))
    history = [{"scheduler": f"{i+1} {names[h.get('segment', r['scheduler'])]}", **h}
               for i,r in enumerate(runs) for h in r["history"]]
    if history:
        frame = pd.DataFrame(history).melt(id_vars=["scheduler","time"],
            value_vars=["queue_length","utilisation","avg_wait","max_wait","completed"],
            var_name="metric", value_name="value")
        chart = alt.Chart(frame).mark_line().encode(x="time:Q", y="value:Q",
                    color="scheduler:N").properties(height=160).facet(row="metric:N")
        # Overlay switch markers on each metric panel.
        if data["mode"] == "switch" and runs[0]["switches"]:
            panels = []
            for metric in frame.metric.unique():
                panel = alt.Chart(frame[frame.metric == metric]).mark_line().encode(
                    x="time:Q", y=alt.Y("value:Q", title=metric), color="scheduler:N").properties(height=150)
                panels.append(switch_rules(panel, runs[0]["switches"]))
            st.altair_chart(alt.vconcat(*panels), use_container_width=True)
        else:
            st.altair_chart(chart, use_container_width=True)
    for i,r in enumerate(runs):
        events = r["events"]
        if events:
            st.write(f"Timeline · {i+1} {names[r['scheduler']]}")
            df = pd.DataFrame(events)
            df["color"] = df.apply(lambda e: f"Running · {e.gpu_type}" if e.state == "running" else e.state, axis=1)
            chart = alt.Chart(df).mark_bar().encode(x="start:Q", x2="end:Q", y="job:N",
                     color="color:N", tooltip=["job","state","start","end","gpu_type"])
            st.altair_chart(switch_rules(chart, r["switches"]), use_container_width=True)
    rows = [(r["scheduler"], r["metrics"]) for r in runs]
    if data["mode"] == "switch":
        segments = runs[0]["segments"]
        rows = [(f"{s['scheduler']} {s['start']}-{s['end']}", s["metrics"]) for s in segments]
        export_summary = segment_summary(segments)
    else:
        export_summary = summary(rows, rows[0][0])
    st.subheader("Full metrics")
    st.dataframe(pd.DataFrame([{"scheduler":n, **m} for n,m in rows]), use_container_width=True)
    if data["mode"] == "side" and ours and base:
        details = []
        for key, direction in DIRECTION.items():
            a,b = ours["metrics"][key], base["metrics"][key]
            c = change(a,b,direction)
            details.append(dict(metric=key, waitguard=a, baseline=b, direction=direction,
                                change=c["value"], unit=c["unit"], verdict=c["verdict"]))
        st.dataframe(pd.DataFrame(details), use_container_width=True)
    st.download_button("Export CSV", comparison_csv(rows), "comparison.csv", "text/csv")
    st.download_button("Export summary", export_summary, "summary.md", "text/markdown")
live()
