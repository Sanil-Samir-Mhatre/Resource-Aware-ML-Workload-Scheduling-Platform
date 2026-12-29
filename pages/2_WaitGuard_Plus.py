"""Simple live comparison of the three scheduling policies."""
import inspect
from html import escape

import pandas as pd
import streamlit as st

from core.policies.enhanced import EnhancedPolicy
from metrics.compute import compute
from sim.compare import Comparison
from sim.engine import Simulator
from sim.enhanced_workloads import (ALL_SCENARIOS, QUICK_LIMITS, SCENARIOS,
                                    STRESS_SCENARIOS, demo_workload)

POLICIES = ("efficiency", "waitguard", "waitguard_plus")
NAMES = dict(zip(POLICIES, ("Gavel · simplified", "WaitGuard", "WaitGuard+")))
ROUND = 30


def as_rounds(seconds):
    return round(seconds / ROUND, 1)


def waiting_limit(key, full):
    return (ALL_SCENARIOS[key]["w_rounds"] if full else
            QUICK_LIMITS.get(key, ALL_SCENARIOS[key]["w_rounds"])) * ROUND
SEEDS = {"normal": 0, "tradeoff": 7, "churn": 7, "mixed": 12}
REASONS = {"urgent": "Waiting limit reached",
           "share deficit or backfill": "Selected by the GPU sharing rule",
           "efficiency share deficit": "Selected for efficient GPU use",
           "enhanced placement or early service": "Selected by the extra placement rules",
           "no feasible free GPU group": "Not enough suitable free GPUs",
           "policy priority": "Other jobs were selected this round",
           "checkpointing": "Saving progress"}


def choose_case(key):
    st.session_state.wg_live_case = key
    st.session_state.wg_live_config = None


def gpu_view(nodes, run, now):
    sample = max(0, now - 0.000001)
    decision = run.decisions[-1] if run.decisions else {}
    if decision.get("time") != now - ROUND:
        decision = {}
    active = {e["job"]: e["state"] for e in run.events
              if e["start"] <= sample < e["end"]}
    slots = {gpu: job for job, group in decision.get("placements", {}).items()
             if active.get(job) == "running" for gpu in group}
    held = {gpu for r in decision.get("reservations", []) for gpu in r["gpus"]}
    blocks = []
    for node in nodes:
        blocks.append(f'<div style="font-size:12px;margin:8px 0 3px">{escape(node.id)} · '
                      f'{escape(node.gpu_type)}</div><div style="display:flex;gap:4px;flex-wrap:wrap">')
        for i in range(node.count):
            gpu = f"{node.id}/{i}"
            label, color, ink = ((slots[gpu], "#bbf7d0", "#166534") if gpu in slots else
                                 ("Held", "#fde68a", "#92400e") if gpu in held else
                                 ("Free", "#e2e8f0", "#475569"))
            fraction = (1 - run.states[label].remaining / run.states[label].job.iterations
                        if gpu in slots else 0)
            bar = (f'<div style="height:4px;background:#86efac;border-radius:4px;margin-top:4px">'
                   f'<div style="height:4px;width:{fraction * 100:.1f}%;background:#15803d;'
                   f'border-radius:4px"></div></div>' if gpu in slots else "")
            blocks.append(f'<div style="flex:1 1 48px;min-width:45px;padding:6px 2px;'
                          f'border-radius:7px;background:{color};color:{ink};text-align:center;'
                          f'font-size:11px;overflow-wrap:anywhere">GPU {i}<br><b>{escape(label)}</b>{bar}</div>')
        blocks.append("</div>")
    st.html("".join(blocks))
    return active


def allocation_table(run, now):
    decision = run.decisions[-1] if run.decisions else {}
    reasons = decision.get("reasons", {}) if decision.get("time") == now - ROUND else {}
    limit = run.config["w_max"]
    rows = []
    for s in sorted(run.states.values(), key=lambda state: (state.job.arrival, state.job.id)):
        if s.finish is not None:
            status, wait, priority, why = "Finished", 0, "Done", "Work completed"
        elif s.job.arrival > now:
            status, wait, priority, why = "Not arrived", 0, "—", "Arrival time is in the future"
        elif s.admitted is None:
            status, wait, priority, why = "Admission queue", 0, "—", "Waiting to enter the scheduler"
        elif s.ready_at > now:
            status, wait, priority, why = "Checkpointing", s.waited(now), "—", "Saving progress before running again"
        elif s.placement:
            status, wait = "Running", 0
            priority = "Urgent" if reasons.get(s.job.id) == "urgent" else "Normal"
            reason = reasons.get(s.job.id, "GPU allocation selected")
            why = REASONS.get(reason, reason)
        else:
            wait = s.waited(now)
            guarded = run.name in ("waitguard", "waitguard_plus") and limit is not None
            priority = "Urgent next round" if guarded and wait >= limit else "Normal"
            status = "Waiting"
            why = ("Waiting limit reached; gets priority at the next round" if priority == "Urgent next round"
                   else REASONS.get(reasons.get(s.job.id), "Waiting for a suitable GPU"))
        rows.append({"Job": s.job.id, "Status": status,
                     "GPU slots": ", ".join(f"{g.node}/{g.index}" for g in s.placement) or "—",
                     "Wait (rounds)": as_rounds(wait), "Priority": priority, "Why": why})
    return pd.DataFrame(rows)


@st.fragment(run_every="1s")
def live_view():
    comparison = st.session_state.wg_live
    nodes = st.session_state.wg_live_nodes
    job_count = st.session_state.wg_live_job_count
    controls = st.columns(3)
    if controls[0].button("▶ Resume", key="wg_resume", disabled=comparison.done):
        st.session_state.wg_playing = True
    if controls[1].button("⏸ Pause", key="wg_pause"):
        st.session_state.wg_playing = False
    if controls[2].button("↻ Restart", key="wg_restart"):
        st.session_state.wg_live_config = None
        st.rerun()
    if st.session_state.wg_playing:
        st.session_state.wg_credit += st.session_state.wg_speed
        steps = int(st.session_state.wg_credit)
        st.session_state.wg_credit -= steps
        for _ in range(steps):
            if comparison.done or comparison.now >= 4000 * ROUND:
                st.session_state.wg_playing = False
                break
            comparison.step(snapshots=False)
        if comparison.done:
            st.session_state.wg_playing = False
    status = "Finished" if comparison.done else "Live" if st.session_state.wg_playing else "Paused"
    st.subheader(f"{status} · Round {int(comparison.now / ROUND)}")
    st.caption("Each round is one scheduling turn. Green is running, grey is free, "
               "amber is reserved. All three use the same clock.")
    for col, run in zip(st.columns(3), comparison.runs):
        with col:
            st.markdown(f"### {NAMES[run.name]}")
            active = gpu_view(nodes, run, comparison.now)
            m = compute(run)
            st.progress(m["completed"] / job_count,
                        text=f"{m['completed']} of {job_count} jobs finished")
            st.metric("Longest wait so far", f"{as_rounds(m['max_wait']):g} rounds")
            st.metric("Average completion so far", f"{as_rounds(m['avg_completion']):g} rounds"
                      if m["completed"] else "—")
            st.caption(f"Jobs beyond limit · {m['starved']}  |  GPU use · {m['utilisation']:.0%}")
            job = run.states[st.session_state.wg_focus]
            fraction = max(0.0, min(1.0, 1 - job.remaining / job.job.iterations))
            job_status = ("finished" if job.finish is not None else "running" if job.placement
                          else "not arrived" if job.admitted is None else "waiting")
            st.progress(fraction, text=f"Job {job.job.id} · {job_status} · {fraction:.0%} done")
            decision = run.decisions[-1] if run.decisions else {}
            urgent = [j for j, reason in decision.get("reasons", {}).items() if reason == "urgent"]
            st.caption("Last turn · " + ("Priority given to " + ", ".join(urgent) if urgent else
                       f"{len(decision.get('placements', {}))} jobs allocated"))
            waiting = [s.job.id for s in run.states.values()
                       if s.admitted is not None and s.finish is None
                       and active.get(s.job.id) not in ("running", "checkpointing")]
            st.caption("Waiting · " + (", ".join(waiting) or "None"))
    if comparison.now >= 4000 * ROUND and not comparison.done:
        st.warning("The simulation reached its round limit before all jobs finished.")
    with st.expander("Which job gets which GPU?", expanded=True):
        st.caption("A GPU slot is one available GPU. Priority and reasons reflect the current round.")
        tabs = st.tabs([NAMES[r.name] for r in comparison.runs])
        for tab, run in zip(tabs, comparison.runs):
            with tab:
                st.dataframe(allocation_table(run, comparison.now), hide_index=True, width="stretch")
    with st.expander("How is starvation handled?"):
        st.write("Starvation means a job keeps waiting while other jobs get to run.")
        st.write("Gavel · simplified chooses jobs using GPU speed and target shares. "
                 "It has no extra waiting-time override in this comparison.")
        st.write("WaitGuard checks each job's continuous wait at the start of a round. "
                 "When it reaches the waiting limit, that job goes ahead of normal-priority jobs.")
        st.write("WaitGuard+ keeps that rule. It can also hold free GPU slots for one "
                 "multi-GPU job after half the waiting limit. It prefers keeping jobs "
                 "in place and fitting jobs into smaller free groups.")
        st.info("A priority does not guarantee an immediate GPU. A job still needs enough "
                "suitable GPUs on one machine. The check happens every 30 simulated seconds.")
    history = [{"Round": int(p["time"] / ROUND), "Scheduler": NAMES[r.name],
                "Longest wait (rounds)": as_rounds(p["max_wait"]), "Finished jobs": p["completed"],
                "GPU utilisation": p["utilisation"] * 100}
               for r in comparison.runs for p in r.history]
    with st.expander("Live chart and result details"):
        if history:
            metric = st.selectbox("Chart", ["Longest wait (rounds)", "Finished jobs", "GPU utilisation"],
                                  key="wg_chart")
            chart = pd.DataFrame(history).pivot(index="Round", columns="Scheduler", values=metric)
            st.line_chart(chart)
        rows = []
        for r in comparison.runs:
            m = compute(r)
            rows.append({"Scheduler": NAMES[r.name], "Finished": m["completed"],
                         "Longest wait (rounds)": as_rounds(m["max_wait"]),
                         "Average completion (rounds)": as_rounds(m["avg_completion"]),
                         "Jobs beyond limit": m["starved"], "Interruptions": m["preemptions"],
                         "GPU use (%)": round(m["utilisation"] * 100, 1)})
        st.caption("Final results" if comparison.done else "So far · completion averages use finished jobs only.")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.download_button("Download CSV", pd.DataFrame(rows).to_csv(index=False),
                           "waitguard-comparison.csv", "text/csv")


@st.cache_data(show_spinner=False, max_entries=8)
def feature_tests(key, cost, full):
    nodes, jobs = demo_workload(key, quick=not full)
    limit = waiting_limit(key, full)
    rows = []
    for label, flags in [("All changes", {}), ("Without retention", {"retention": False}),
                         ("Without packing", {"packing": False}),
                         ("Without reservation", {"reservation": False}),
                         ("Without bounded score", {"bounded_score": False})]:
        run = Simulator(nodes, jobs, "waitguard_plus", round_seconds=ROUND,
                        w_max=limit, checkpoint_seconds=cost)
        run.policy = EnhancedPolicy(w_max=limit, **flags)
        run.configure_policy()
        run.run(4000)
        m = compute(run)
        rows.append({"Version": label, "Finished": run.done,
                     "Average completion (rounds)": as_rounds(m["avg_completion"]),
                     "Longest wait (rounds)": as_rounds(m["max_wait"]), "Interruptions": m["preemptions"]})
    return rows


st.set_page_config(page_title="WaitGuard Plus", layout="wide")
st.title("Live scheduling comparison")
st.caption("Pick an example. All three schedulers start automatically on identical jobs and GPUs.")
st.info("Gavel here is a simplified Gavel-inspired baseline. WaitGuard adds a waiting rule. "
        "WaitGuard+ also tries to keep jobs in place, pack GPUs and reserve slots.")
if "wg_live_case" not in st.session_state:
    choose_case("starvation")
for col, (key, case) in zip(st.columns(4), SCENARIOS.items()):
    col.button(case["title"], key=f"wg_case_{key}", on_click=choose_case, args=(key,),
               type="primary" if st.session_state.wg_live_case == key else "secondary")
with st.expander("More examples"):
    for key, case in STRESS_SCENARIOS.items():
        st.button(case["title"], key=f"wg_case_{key}", on_click=choose_case, args=(key,))
key = st.session_state.wg_live_case
case = ALL_SCENARIOS[key]
full = st.session_state.get("wg_full_inputs", False)
limit = waiting_limit(key, full)
nodes, jobs = demo_workload(key, quick=not full)
st.subheader(case["title"])
st.write("Five short jobs compete for four GPUs." if not full and key in QUICK_LIMITS
         else case["description"])
st.caption(f"Inputs · {len(jobs)} jobs · {sum(n.count for n in nodes)} GPUs · "
           f"{as_rounds(limit):g} rounds waiting limit")
with st.expander("Settings and input details"):
    st.checkbox("Use original full-length inputs", key="wg_full_inputs",
                help="Quick demos use shorter jobs and waiting limits for the first two examples.")
    cost = st.slider("Checkpoint time (seconds)", 0, 30, case["cost"], key=f"wg_cost_{key}")
    st.dataframe(pd.DataFrame([{"Job": j.id, "Arrives after (rounds)": as_rounds(j.arrival),
                               "GPUs": j.gpus, "Memory (GiB)": j.memory,
                               "Work (iterations)": round(j.iterations, 1),
                               **{f"Speed on {t} (work/s)": round(v, 2)
                                  for t, v in j.throughput.items()}} for j in jobs]),
                 hide_index=True, width="stretch")
    st.write("Each job is a piece of work. A GPU is a processor that runs it. "
             "The waiting limit makes a waiting job urgent at the next scheduling round.")
    st.write("GPU machines and memory")
    st.dataframe(pd.DataFrame([{"Machine": n.id, "GPU type": n.gpu_type,
                               "Number of GPUs": n.count, "Memory per GPU (GiB)": n.memory}
                              for n in nodes]), hide_index=True, width="stretch")
    st.write(f"Random seed · {SEEDS[key]}" if key in SEEDS else "Random seed · fixed example")
    st.write(f"Waiting limit · {as_rounds(limit):g} rounds")
    st.write(f"One round represents {ROUND} simulated seconds.")
    st.write(f"Early reservation check · {as_rounds(limit / 2):g} rounds")
    st.write("Memory rule · a GPU needs at least 10% more memory than the job requests.")
    st.write("Checkpoint time is the time spent saving progress when a running job moves. "
             "The speed setting changes playback only. It does not change scheduling decisions.")
    st.write("All three use the same GPU speed profiles and can admit up to 100 jobs. "
             "A job must fit on one machine. Scheduling decisions happen once per round.")
    st.write("The baseline aims for efficient GPU use. WaitGuard adds waiting priority. "
             "WaitGuard+ also prefers keeping a job in place when saving progress costs time, "
             "and may hold slots for a large job.")
    st.write("WaitGuard+ gives a kept allocation a small score bonus. "
             "The bonus is checkpoint time divided by round time, capped at 0.25. "
             "Its share score is target share divided by target plus received share.")
if f"wg_cost_{key}" in st.session_state:
    cost = st.session_state[f"wg_cost_{key}"]
else:
    cost = case["cost"]
st.selectbox("Animation speed", [0.5, 1, 2, 5, 20], index=1, key="wg_round_speed",
             format_func=lambda n: {0.5: "Very slow · 1 round every 2 seconds",
                                     1: "Slow · 1 round per second", 2: "Normal · 2 rounds per second",
                                     5: "Fast · 5 rounds per second",
                                     20: "Very fast · 20 rounds per second"}[n])
st.session_state.wg_speed = st.session_state.wg_round_speed
job_ids = [j.id for j in jobs]
st.selectbox("Follow one job across all three", job_ids, index=job_ids.index("C") if "C" in job_ids else 0,
             key="wg_focus")
config = (key, cost, full)
if st.session_state.get("wg_live_config") != config:
    st.session_state.wg_live = Comparison(nodes, jobs, POLICIES, round_seconds=ROUND,
                                          w_max=limit, checkpoint_seconds=cost)
    st.session_state.wg_live_nodes = nodes
    st.session_state.wg_live_job_count = len(jobs)
    st.session_state.wg_live_config = config
    st.session_state.wg_playing = True
    st.session_state.wg_credit = 0.0
    st.session_state.pop("wg_features", None)
st.info(f"Starvation means a job keeps waiting. At {as_rounds(limit):g} rounds of waiting, "
        "WaitGuard and WaitGuard+ give it priority at the next round if suitable GPUs are free.")
st.caption(case["watch"])
live_view()
with st.expander("How WaitGuard+ works"):
    st.write("It gives a small preference to keeping a job on its current GPUs, "
             "packs jobs into smaller free groups when suitable, and can hold slots "
             "for a long-waiting job that needs multiple GPUs. It also adjusts the share score. "
             "These rules can help or hurt depending on the workload.")
    st.code(inspect.getsource(EnhancedPolicy.schedule), language="python")
    if st.button("Test each change separately"):
        st.session_state.wg_playing = False
        with st.spinner("Testing the changes…"):
            st.session_state.wg_features = feature_tests(key, cost, full)
    if "wg_features" in st.session_state:
        st.dataframe(pd.DataFrame(st.session_state.wg_features), hide_index=True, width="stretch")
st.caption("These are simulated results. One example does not establish that a policy is better.")
