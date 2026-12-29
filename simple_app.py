"""A standalone, simplified view of the shared WaitGuard simulator."""
import pandas as pd
import streamlit as st

from core.policies import LABELS
from metrics.compute import DIRECTION, change, compute
from sim.compare import Comparison
from sim.workloads import default_nodes, starvation_workload, synthetic

st.set_page_config(page_title="WaitGuard Simple", layout="wide")
st.title("WaitGuard Simple")
st.caption("Compare GPU scheduling policies on the same simulated jobs. No API or GPU is required.")

def create_comparison(baseline, workload, seed, count, wait_rounds):
    jobs = starvation_workload() if workload == "Starvation example" else synthetic(
        seed, count=count, arrival_rate=.15)
    return Comparison(default_nodes(), jobs, [baseline, "waitguard"],
                      round_seconds=30, w_max=wait_rounds * 30, objective="efficiency")

with st.sidebar:
    st.header("Experiment")
    baseline = st.selectbox("Compare WaitGuard against", ["efficiency", "fifo", "fairness", "srtf", "las", "kubernetes"],
                            format_func=lambda key: LABELS[key][0])
    workload = st.selectbox("Workload", ["Starvation example", "Random jobs"])
    seed = st.number_input("Random seed", min_value=0, value=0, step=1, disabled=workload != "Random jobs")
    count = st.slider("Number of random jobs", 5, 50, 20, disabled=workload != "Random jobs")
    wait_rounds = st.slider("Waiting limit (rounds)", 1, 20, 10)
    steps = st.slider("Playback speed", 1, 10, 3, help="Scheduling rounds per refresh")
    st.caption("Each round is 30 simulated seconds.")
    if st.button("Reset with these settings", type="primary", width="stretch"):
        st.session_state.comparison = create_comparison(baseline, workload, int(seed), count, wait_rounds)
        st.session_state.settings = (baseline, workload, wait_rounds)
        st.session_state.playing = False

    if "comparison" not in st.session_state:
        st.session_state.comparison = create_comparison(baseline, workload, int(seed), count, wait_rounds)
        st.session_state.settings = (baseline, workload, wait_rounds)
        st.session_state.playing = False

    a, b = st.columns(2)
    if a.button("Start", width="stretch"):
        st.session_state.playing = not st.session_state.comparison.done
    if b.button("Pause", width="stretch"):
        st.session_state.playing = False
    if st.button("Next round", width="stretch", disabled=st.session_state.playing):
        if not st.session_state.comparison.done:
            st.session_state.comparison.step()

@st.fragment(run_every="750ms")
def display():
    comparison = st.session_state.comparison
    if st.session_state.playing:
        for _ in range(steps):
            if comparison.done:
                break
            comparison.step()
        if comparison.done:
            st.session_state.playing = False

    base_name, selected_workload, limit = st.session_state.settings
    st.info(f"{selected_workload} · {LABELS[base_name][0]} vs WaitGuard · "
            f"Waiting limit {limit * 30} seconds")
    state = "Complete" if comparison.done else "Running" if st.session_state.playing else "Paused"
    st.write(f"**{state}** · Simulated time {comparison.now:.0f} s")

    base, guard = [compute(run) for run in comparison.runs]
    st.subheader("Results so far")
    cols = st.columns(4)
    metrics = [("avg_completion", "Average completion", " s", "lower"),
               ("max_wait", "Maximum wait", " s", "lower"),
               ("starved", "Starved jobs", "", "lower"),
               ("utilisation", "GPU utilisation", "%", "higher")]
    for col, (key, title, unit, direction) in zip(cols, metrics):
        factor = 100 if key == "utilisation" else 1
        delta = change(guard[key], base[key], direction)
        with col:
            st.metric(title, f"{guard[key] * factor:.1f}{unit}",
                      f"{delta['value']:+.1f}{'%' if delta['unit'] == '%' else ' difference'} · {delta['verdict']}",
                      delta_color="off")
            st.caption(f"WaitGuard · baseline {base[key] * factor:.1f}{unit} · {direction} is better")
    st.caption(f"Completed: baseline {base['completed']} · WaitGuard {guard['completed']}. "
               f"Unfinished: baseline {base['unfinished']} · WaitGuard {guard['unfinished']}. "
               "Completion averages include finished jobs only.")

    st.subheader("Comparison")
    st.dataframe(pd.DataFrame([
        {"Metric": title, LABELS[base_name][0]: round(base[key] * (100 if key == "utilisation" else 1), 2),
         "WaitGuard": round(guard[key] * (100 if key == "utilisation" else 1), 2)}
        for key, title, unit, direction in metrics
    ]), hide_index=True, width="stretch")

    history = []
    for run in comparison.runs:
        for point in run.history:
            history.append({"Time (s)": point["time"], "Scheduler": LABELS[run.name][0],
                            "Maximum wait (s)": point["max_wait"],
                            "Completed jobs": point["completed"]})
    if history:
        frame = pd.DataFrame(history)
        left, right = st.columns(2)
        with left:
            st.write("Maximum wait over time")
            st.line_chart(frame, x="Time (s)", y="Maximum wait (s)", color="Scheduler")
        with right:
            st.write("Completed jobs over time")
            st.line_chart(frame, x="Time (s)", y="Completed jobs", color="Scheduler")

    with st.expander("Inspect individual jobs"):
        rows = []
        for run in comparison.runs:
            for job_id, job in run.states.items():
                rows.append({"Scheduler": LABELS[run.name][0], "Job": job_id,
                             "Remaining iterations": round(job.remaining, 1),
                             "Status": "Completed" if job.finish is not None else
                                       "Running" if job.placement else
                                       "Waiting" if job.admitted is not None else "Not admitted",
                             "GPU type": job.placement[0].gpu_type if job.placement else "—"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

display()

st.caption("For research reports, cluster replay and detailed controls, use the full dashboard on port 8501.")
