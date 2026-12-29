"""Teaching page for the simple dashboard."""
from dataclasses import asdict
from html import escape
import inspect

import pandas as pd
import streamlit as st
import altair as alt

from core.policies import make_policy
from core.policies.shares import SharePolicy, target_shares
from education.gavel_round import max_min_shares, round_priorities, schedule_round
from metrics.compute import compute, change
from sim.compare import Comparison
from sim.workloads import default_nodes, starvation_workload, synthetic

st.set_page_config(page_title="Gavel vs WaitGuard", layout="wide")
st.title("Gavel vs WaitGuard")
st.caption("Algorithm guide and one-click simulated experiments")
st.info("The experiments compare our Gavel-inspired efficiency baseline with WaitGuard. "
        "They do not run Stanford's original Gavel software.")
st.page_link("pages/2_WaitGuard_Plus.py", label="Explore experimental WaitGuard+ and animated replays")
with st.expander("What changes in experimental WaitGuard+?"):
    st.table([
        {"Change": "Checkpoint-aware retention", "Baseline": "Uses share deficit and placement preferences",
         "WaitGuard+": "Adds a bounded bonus for keeping an existing allocation"},
        {"Change": "GPU packing", "Baseline": "Chooses a fast feasible placement",
         "WaitGuard+": "Prefers tighter node packing when speed and retention tie"},
        {"Change": "Early reservation", "Baseline": "No early hold",
         "WaitGuard+": "May hold free slots on one node for an ageing multi-GPU job"},
        {"Change": "Share score", "Baseline": "Target divided by received share",
         "WaitGuard+": "Uses target / (target + received) before retention bonus"},
    ])
    st.caption("WaitGuard already adds the waiting threshold. These experimental changes can also reduce performance.")

SCENARIOS = {
    "starvation": {
        "title": "1 · A job gets left behind",
        "description": "Four specialist jobs benefit from particular GPUs. Job C has a low efficiency share.",
        "workload": "starvation", "seed": None, "count": 5, "rounds": 10,
        "focus": "C",
        "why": "The guard can move C ahead after its continuous wait reaches 10 rounds."
    },
    "tight": {
        "title": "2 · A tighter waiting limit",
        "description": "Use the same five jobs with a two-round waiting threshold.",
        "workload": "starvation", "seed": None, "count": 5, "rounds": 2,
        "focus": "C",
        "why": "A shorter threshold can interrupt more running jobs. Check the preemption count."
    },
    "normal": {
        "title": "3 · Normal workload",
        "description": "Twenty seeded jobs arrive over time with a relatively generous waiting limit.",
        "workload": "random", "seed": 0, "count": 20, "rounds": 10,
        "why": "If no job crosses the threshold at a decision boundary, the guard can leave the schedule unchanged."
    },
    "tradeoff": {
        "title": "4 · Waiting vs completion time",
        "description": "A different seeded workload tests whether shorter waits come with a completion-time cost.",
        "workload": "random", "seed": 7, "count": 20, "rounds": 5,
        "why": "Compare both metrics. A waiting improvement can come with a higher average completion time."
    },
}

@st.cache_data(show_spinner=False, max_entries=4)
def run_scenario(key):
    scenario = SCENARIOS[key]
    jobs = (starvation_workload() if scenario["workload"] == "starvation"
            else synthetic(scenario["seed"], scenario["count"], .15))
    comparison = Comparison(default_nodes(), jobs, ["efficiency", "waitguard"],
                            round_seconds=30, w_max=scenario["rounds"] * 30,
                            objective="efficiency", checkpoint_seconds=0).run()
    rows = [compute(run) for run in comparison.runs]
    focus = scenario.get("focus")
    if not focus:
        baseline = comparison.runs[0]
        waiting = {j.id: 0 for j in jobs}
        for event in baseline.events:
            if event["state"] == "waiting":
                waiting[event["job"]] += event["end"] - event["start"]
        focus = max(waiting, key=waiting.get)
    traces = []
    history = []
    for run in comparison.runs:
        events = [e for e in run.events if e["job"] == focus]
        starts = [e["start"] for e in events if e["state"] == "running"]
        traces.append({"scheduler": run.name, "first_start": min(starts) if starts else None,
                       "finish": run.states[focus].finish, "events": events})
        history.extend({"Scheduler": "Gavel-style baseline" if run.name == "efficiency" else "WaitGuard",
                        "Time (s)": point["time"], "Maximum wait (s)": point["max_wait"],
                        "Completed jobs": point["completed"], "GPU utilisation (%)": point["utilisation"] * 100,
                        "Average completion (s)": point["avg_completion"]}
                       for point in run.history)
    return {"metrics": rows, "done": comparison.done, "focus": focus, "traces": traces,
            "jobs": [asdict(j) for j in jobs], "history": history}

def flowchart(guard):
    """Draw two readable, self-contained SVG flowcharts."""
    if guard:
        return guard_flowchart()
    width = 620
    steps = (["Read jobs and GPU profiles", "Filter GPUs by memory",
              "Calculate target shares", "Check waiting times",
              "Urgent jobs?", "Place urgent jobs first / fill remaining GPUs",
              "Run or checkpoint jobs", "Update progress and waiting times"] if guard else
             ["Read jobs and GPU profiles", "Calculate target shares",
              "Calculate share-deficit priorities", "Greedily select fitting jobs",
              "Place jobs and run the round", "Update received GPU time"])
    height = 70 * len(steps) + 44
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 Z" fill="#64748b"/></marker></defs>',
             f'<rect width="{width}" height="{height}" fill="#f8fafc" rx="12"/>']
    for i, label in enumerate(steps):
        y = 15 + i * 70
        color = "#dbeafe" if not guard or i < 3 else "#dcfce7"
        parts.append(f'<rect x="34" y="{y}" width="482" height="46" rx="9" fill="{color}" stroke="#64748b"/>')
        parts.append(f'<text x="275" y="{y+28}" text-anchor="middle" font-family="Arial" font-size="16" fill="#172033">{escape(label)}</text>')
        if i < len(steps) - 1:
            parts.append(f'<path d="M275 {y+46} V{y+68}" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>')
    bottom = 15 + (len(steps)-1)*70 + 23
    parts.append(f'<path d="M516 {bottom} H565 V38 H518" stroke="#64748b" stroke-width="2" fill="none" marker-end="url(#arrow)"/>')
    parts.append(f'<text x="580" y="{height/2}" transform="rotate(-90 580 {height/2})" text-anchor="middle" font-family="Arial" font-size="13" fill="#475569">Next round / update</text>')
    parts.append('</svg>')
    return "".join(parts)

def guard_flowchart():
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="620" height="690" viewBox="0 0 620 690">',
             '<defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
             '<path d="M0 0 L8 4 L0 8 Z" fill="#64748b"/></marker></defs>',
             '<rect width="620" height="690" rx="12" fill="#f8fafc"/>']
    def box(x, y, w, label, color):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="44" rx="8" fill="{color}" stroke="#64748b"/>')
        parts.append(f'<text x="{x+w/2}" y="{y+27}" text-anchor="middle" font-family="Arial" font-size="15" fill="#172033">{escape(label)}</text>')
    def arrow(path):
        parts.append(f'<path d="{path}" fill="none" stroke="#64748b" stroke-width="2" marker-end="url(#a)"/>')
    for y, label in [(15, "Read jobs and GPU profiles"), (82, "Check GPU memory"),
                     (149, "Calculate target shares"), (216, "Check continuous waits")]:
        box(85, y, 380, label, "#dbeafe" if y < 149 else "#dcfce7")
        arrow(f"M275 {y+44} V{y+65}")
    parts.append('<path d="M275 283 L390 329 L275 375 L160 329 Z" fill="#fef3c7" stroke="#64748b"/>')
    parts.append('<text x="275" y="334" text-anchor="middle" font-family="Arial" font-size="15">Urgent jobs?</text>')
    arrow("M160 329 H76 V401 H160")
    parts.append('<text x="84" y="321" font-family="Arial" font-size="13">Yes</text>')
    box(160, 390, 230, "Place urgent jobs first", "#bbf7d0")
    arrow("M275 434 V461")
    arrow("M390 329 H500 V483 H468")
    parts.append('<text x="463" y="321" font-family="Arial" font-size="13">No</text>')
    box(85, 461, 383, "Fill remaining GPUs by share deficit", "#dcfce7")
    arrow("M275 505 V528")
    box(85, 528, 383, "Run or checkpoint jobs", "#dcfce7")
    arrow("M275 572 V595")
    box(85, 595, 383, "Update progress and urgency", "#dcfce7")
    arrow("M468 617 H562 V37 H467")
    parts.append('<text x="580" y="350" transform="rotate(-90 580 350)" text-anchor="middle" font-family="Arial" font-size="13">Next round</text>')
    parts.append("</svg>")
    return "".join(parts)

st.subheader("Choose a ready-made experiment")
st.write("Click one button. The workload, waiting limit and comparison are set automatically.")
if "scenario" not in st.session_state:
    st.session_state.scenario = "starvation"
for columns, keys in zip([st.columns(2), st.columns(2)],
                         [("starvation", "tight"), ("normal", "tradeoff")]):
    for col, key in zip(columns, keys):
        with col:
            if st.button(SCENARIOS[key]["title"], key="scenario-" + key,
                         type="primary" if st.session_state.scenario == key else "secondary",
                         width="stretch"):
                st.session_state.scenario = key
                st.rerun()

key = st.session_state.scenario
scenario = SCENARIOS[key]
simulation, gavel, guard, changes = st.tabs(
    ["Simulation", "Gavel algorithm", "WaitGuard algorithm", "Exact changes and code"])

with simulation:
    st.subheader(scenario["title"])
    st.write(scenario["description"])
    with st.spinner("Running both schedulers on identical jobs…"):
        result = run_scenario(key)
    st.markdown("#### Inputs used")
    inputs = [
        ("Workload", "Specialist jobs" if scenario["workload"] == "starvation" else "Seeded random jobs",
         "The exact same job list is given to both virtual clusters."),
        ("Job count", scenario["count"], "Number of submitted training jobs."),
        ("Seed", scenario["seed"] if scenario["seed"] is not None else "Not needed",
         "A seed repeats random arrivals, sizes and speeds. The specialist example is fixed."),
        ("GPU layout", "2 fast (40 GiB), 2 slow (16 GiB)",
         "Each GPU runs at most one job. Memory is checked with a 10% margin."),
        ("Round length", "30 seconds", "The scheduler makes a new placement decision at each boundary."),
        ("Waiting limit", f"{scenario['rounds']} rounds = {scenario['rounds']*30} seconds",
         "WaitGuard prioritises a job after its continuous admitted wait reaches this limit. "
         "The baseline uses the same threshold for counting starved jobs."),
        ("Base objective", "Efficiency", "Both use our normalized-throughput allocation policy."),
        ("Checkpoint cost", "0 seconds", "The simulation records preemptions without charging time for saving."),
        ("Arrival rate", "Fixed at 0" if scenario["workload"] == "starvation" else "0.15 jobs/s",
         "Specialists all arrive at time zero. Random arrivals use a seeded exponential distribution."),
    ]
    st.dataframe(pd.DataFrame([(a, str(b), c) for a,b,c in inputs], columns=["Input", "Value", "Meaning"]), hide_index=True,
                 width="stretch", column_config={"Meaning": st.column_config.TextColumn(width="large")})
    with st.expander("See every job input"):
        jobs = []
        for j in result["jobs"]:
            jobs.append({"Job": j["id"], "Arrival (s)": round(j["arrival"], 2),
                         "Iterations": round(j["iterations"], 2), "GPUs": j["gpus"],
                         "Memory (GiB)": j["memory"], "Fast iterations/s": j["throughput"].get("fast"),
                         "Slow iterations/s": j["throughput"].get("slow")})
        st.dataframe(pd.DataFrame(jobs), hide_index=True, width="stretch")
        st.caption("Iterations are the work remaining at submission. Throughput is the job's speed on each GPU type.")
    st.markdown("#### Outputs")
    if not result["done"]:
        st.warning("The simulation reached its round limit. Values are partial.")
    base, ours = result["metrics"]
    st.markdown("#### Graphical comparison")
    st.caption("Each pair uses the selected scenario's results. The baseline and WaitGuard receive identical jobs.")
    colors = alt.Scale(domain=["Gavel-style baseline", "WaitGuard"], range=["#2563eb", "#16a34a"])
    graph_metrics = [
        ("avg_completion", "Average completion", "Seconds · lower is better", 1),
        ("max_wait", "Maximum wait", "Seconds · lower is better", 1),
        ("starved", "Starved jobs", "Jobs · lower is better", 1),
        ("utilisation", "GPU utilisation", "Percent · higher means more GPU use", 100),
    ]
    for pair in (graph_metrics[:2], graph_metrics[2:]):
        for col, (metric, title, meaning, factor) in zip(st.columns(2), pair):
            with col:
                st.write(f"**{title}**")
                frame = pd.DataFrame([
                    {"Scheduler": "Gavel-style baseline", "Value": base[metric] * factor},
                    {"Scheduler": "WaitGuard", "Value": ours[metric] * factor},
                ])
                chart = alt.Chart(frame).encode(
                    x=alt.X("Scheduler:N", title=None, sort=["Gavel-style baseline", "WaitGuard"]),
                    y=alt.Y("Value:Q", title="%" if factor == 100 else "Jobs" if metric == "starved" else "Seconds"),
                    color=alt.Color("Scheduler:N", scale=colors, legend=None),
                    tooltip=["Scheduler:N", alt.Tooltip("Value:Q", format=".2f")])
                bars = chart.mark_bar(size=52)
                labels = chart.mark_text(dy=-8, color="#334155").encode(text=alt.Text("Value:Q", format=".2f"))
                st.altair_chart((bars + labels).properties(height=210), width="stretch")
                st.caption(meaning)
    if result["history"]:
        st.markdown("#### Performance over time")
        history = pd.DataFrame(result["history"])
        for col, metric in zip(st.columns(2), ["Maximum wait (s)", "Completed jobs"]):
            with col:
                line = alt.Chart(history).mark_line().encode(
                    x=alt.X("Time (s):Q", title="Simulated time (s)"),
                    y=alt.Y(metric + ":Q", title=metric),
                    color=alt.Color("Scheduler:N", scale=colors, title=None),
                    tooltip=["Scheduler:N", "Time (s):Q", alt.Tooltip(metric + ":Q", format=".2f")]
                ).properties(height=230)
                st.altair_chart(line, width="stretch")
        st.caption("Maximum wait shows the longest admitted waiting gap observed so far. "
                   "Completed jobs counts finished jobs at each round boundary.")
    definitions = [
        ("avg_completion", "Average completion (s)", "lower", "Mean time from submission to finish for completed jobs."),
        ("max_wait", "Maximum wait (s)", "lower", "Longest continuous admitted waiting gap."),
        ("starved", "Starved jobs", "lower", "Jobs with a continuous wait strictly greater than the limit."),
        ("utilisation", "GPU utilisation", "higher", "Running GPU time divided by available GPU time."),
        ("completed", "Completed jobs", "higher", "Number of jobs that finished."),
        ("makespan", "Makespan (s)", "lower", "Time from first arrival to the last terminal event."),
        ("preemptions", "Preemptions", "lower", "Number of times a running job was moved or stopped."),
    ]
    rows = []
    for metric, label, direction, description in definitions:
        factor = 100 if metric == "utilisation" else 1
        delta = change(ours[metric], base[metric], direction)
        rows.append({"Metric": label + (" (%)" if factor == 100 else ""),
                     "Gavel-style baseline": round(base[metric]*factor, 2),
                     "WaitGuard": round(ours[metric]*factor, 2),
                     "Change": f"{delta['value']:+.2f}" + ("%" if delta["unit"] == "%" else " difference"),
                     "Result": delta["verdict"], "Meaning": description})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Meaning": st.column_config.TextColumn(width="large")})
    st.write("**How to read this result**")
    st.write(scenario["why"])
    st.write(f"Maximum wait changed from {base['max_wait']:.1f} s to {ours['max_wait']:.1f} s. "
             f"Average completion changed from {base['avg_completion']:.1f} s to {ours['avg_completion']:.1f} s.")
    st.caption("The change is WaitGuard minus baseline divided by baseline. A zero baseline shows an absolute difference. "
               "These are single-run simulated results.")
    st.markdown(f"#### Follow job {result['focus']}")
    traces = []
    for trace in result["traces"]:
        st.write(f"**{trace['scheduler']}** · first starts at {trace['first_start']} s · finishes at {trace['finish']} s")
        for e in trace["events"]:
            traces.append({"Scheduler": trace["scheduler"], "State": e["state"],
                           "GPU type": e["gpu_type"] or "—", "Start": e["start"], "End": e["end"]})
    with st.expander("Inspect the job's timeline intervals"):
        st.dataframe(pd.DataFrame(traces), hide_index=True, width="stretch")
    if traces:
        timeline = []
        for row in sorted(traces, key=lambda r: (r["Scheduler"], r["Start"])):
            if (timeline and timeline[-1]["Scheduler"] == row["Scheduler"]
                and timeline[-1]["State"] == row["State"]
                and timeline[-1]["GPU type"] == row["GPU type"]
                and abs(timeline[-1]["End"] - row["Start"]) < 1e-8):
                timeline[-1]["End"] = row["End"]
            else:
                timeline.append(dict(row))
        st.altair_chart(alt.Chart(pd.DataFrame(timeline)).mark_bar().encode(
            x=alt.X("Start:Q", title="Simulated seconds"), x2="End:Q",
            y="Scheduler:N", color="State:N", tooltip=["Scheduler", "State", "Start", "End", "GPU type"]
        ).properties(height=100), width="stretch")
        st.caption("Each bar shows the selected job's waiting or running intervals. GPU type appears in the tooltip.")

with gavel:
    st.subheader("How Gavel works")
    st.write("Gavel separates a policy that computes desired time shares from a round mechanism "
             "that tries to realise those shares on actual workers.")
    st.image(flowchart(False), width=620)
    st.markdown("""
1. **Gather inputs.** Record runnable jobs, GPU types and counts, requested GPUs and per-type throughput. Unsupported placements can be excluded.
2. **Estimate performance.** Use supplied or profiled rates. Gavel also describes an estimator for missing co-location rates.
3. **Choose an objective.** Examples include max-min fairness, FIFO, makespan, finish-time fairness and cost. Solve for target time shares under job and capacity constraints.
4. **Rank combinations.** Track time received on each accelerator type. Divide target share by received share to obtain priority. A positive target with no received time gets high priority.
5. **Fill the round.** Select high-priority combinations that fit. Remove conflicting combinations so a job runs at most once per round. Skip combinations that cannot fit.
6. **Place and execute.** Assign workers, favouring consolidated placement where appropriate. Coordinate training through the application interface and update measured service.
7. **Repeat.** Recompute allocations on relevant events or periodically. Jobs can continue or move as the mechanism changes assignments.
""")
    st.caption("Gavel also supports optional co-location and placement-sensitive policies. The diagram summarises the mechanism; "
               "the original paper defines the full variants.")
    st.markdown("**Teaching code for the round selection**")
    st.write("This independently written illustration follows the paper's priority and conflict rules. "
             "It accepts target shares as input and omits the full policy solver and placement machinery.")
    st.code(inspect.getsource(round_priorities) + "\n" + inspect.getsource(schedule_round), language="python")
    with st.expander("Teaching code for Gavel's max-min allocation"):
        st.code(inspect.getsource(max_min_shares), language="python")
        st.caption("This illustrates the first weighted max-min LP without co-location. "
                   "The paper also discusses water filling and other objectives.")
    st.caption("The full Gavel implementation includes its policy solvers and placement machinery. "
               "The teaching code accepts their target shares as input.")
    st.dataframe(pd.DataFrame([
        ("Throughput matrix", "How fast each job runs on each GPU type", "Input to policy"),
        ("Target shares", "Fraction of time each job should receive on each type", "Output of solver"),
        ("Received shares", "Actual time fractions observed so far", "Updated after execution"),
        ("Priorities", "Target divided by received share", "Order for selecting candidates"),
        ("Placement", "A non-conflicting set that fits the worker budget", "Output for the round"),
    ], columns=["Stage", "Meaning", "Role"]), hide_index=True, width="stretch")
    st.markdown("[Read the original Gavel paper, especially sections 3–5](https://cs.stanford.edu/~deepakn/assets/papers/gavel-osdi20.pdf)")
    st.markdown("[Original Gavel source repository](https://github.com/stanford-futuredata/gavel)")
    st.markdown("[Original scheduling mechanism source](https://github.com/stanford-futuredata/gavel/blob/master/scheduler/scheduler.py) · "
                "[Original policy implementations](https://github.com/stanford-futuredata/gavel/tree/master/scheduler/policies)")

with guard:
    st.subheader("How our WaitGuard extension works")
    st.image(flowchart(True), width=620)
    st.markdown("""
1. **Check memory.** Exclude GPU types where estimated memory plus the 10% margin does not fit.
2. **Solve for shares.** Use the same local efficiency or fairness policy as the unguarded version.
3. **Measure waiting.** Compare time since admission or the last run ended with the configured waiting threshold.
4. **Prioritise urgent jobs.** Order them by when they became urgent, then arrival and job ID. Give each its fastest feasible free GPU group.
5. **Fill the rest.** Rank remaining job/type pairs by share deficit and backfill unused capacity.
6. **Run and update.** Keep unchanged placements running. Checkpoint jobs that move, update received time and clear urgency when a job runs.
""")
    st.caption("The threshold triggers priority. It is not an unconditional maximum wait. Multi-GPU jobs, failures and checkpoint delays need separate treatment.")
    st.markdown("**Actual WaitGuard code in this project**")
    st.code(inspect.getsource(SharePolicy.schedule), language="python")
    st.dataframe(pd.DataFrame([
        ("Last run end / admission", "Starts the continuous waiting clock", "State.waited"),
        ("W_max", "Threshold for becoming urgent", "SharePolicy.schedule"),
        ("Urgency timestamp", "Orders urgent jobs by when they crossed the threshold", "SharePolicy.schedule"),
        ("Free feasible GPUs", "Urgent jobs still need a valid GPU allocation", "place"),
        ("Remaining jobs", "Use the same local share-deficit and backfill logic", "SharePolicy.schedule"),
    ], columns=["Input or state", "Meaning", "Code symbol"]), hide_index=True, width="stretch")

with changes:
    st.subheader("What changed, exactly?")
    st.dataframe(pd.DataFrame([
        ("Waiting state", "Received GPU time drives priority", "Adds last-run and urgency timestamps",
         "core/models.py · State.waited"),
        ("Urgency check", "No explicit W_max override in our baseline", "Marks jobs urgent when wait ≥ W_max",
         "core/policies/shares.py · SharePolicy.schedule"),
        ("Placement order", "Starts with share-deficit ranking", "Places urgent jobs before deficit ranking",
         "core/policies/shares.py · SharePolicy.schedule"),
        ("Base allocation", "Efficiency or fairness LP", "Same local LP, optionally with the guard",
         "core/policies/shares.py · target_shares"),
        ("Execution", "Shared rounds and checkpoint model", "Same execution, with urgency cleared on service",
         "sim/engine.py · Simulator.step"),
        ("Evaluation", "Same workload and metric code", "Adds waiting-limit comparisons and experiments",
         "sim/compare.py and metrics/compute.py"),
    ], columns=["Area", "Local baseline", "WaitGuard", "Code location"]), hide_index=True, width="stretch")
    st.warning("The local baseline is a simplified Gavel-inspired implementation. It excludes Gavel's "
               "space-sharing combinations, full placement-sensitive policies, hierarchical objectives and throughput estimator. "
               "Our received-share denominator and normalized efficiency objective also differ from the original paper's general formulation.")
    st.markdown("#### Exact code in this repository")
    source_lines, first_line = inspect.getsourcelines(SharePolicy.schedule)
    start = next(i for i, line in enumerate(source_lines) if "urgent = []" in line)
    end = next(i for i, line in enumerate(source_lines) if "pairs = []" in line)
    st.write(f"**Waiting override** · core/policies/shares.py:{first_line+start}–{first_line+end-1}")
    st.code("".join(source_lines[start:end]), language="python")
    with st.expander("How the two modes are selected"):
        lines, line = inspect.getsourcelines(make_policy)
        st.caption(f"core/policies/__init__.py:{line}")
        st.code("".join(lines), language="python")
    for title, fn in [("Shared allocation solver", target_shares), ("Shared policy and urgency override", SharePolicy.schedule)]:
        source, line = inspect.getsourcelines(fn)
        path = inspect.getsourcefile(fn)
        with st.expander(f"{title} · core/policies/shares.py:{line}"):
            st.code("".join(source), language="python")
    st.write("The urgency block runs only when W_max is set. With W_max=None the same policy uses the "
             "ordinary deficit and backfill path. The code shown is the project's implementation.")
    st.markdown("[Original Gavel implementation](https://github.com/stanford-futuredata/gavel/tree/master/scheduler)")
