# WaitGuard Simple

The original dashboard remains available through `python run.py` on port 8501.

Launch the separate simplified dashboard from the repository root.

```powershell
python -m streamlit run simple_app.py --server.port 8502
```

Open http://localhost:8502. This app runs the shared simulator directly and needs no API server, GPU or Kubernetes cluster.

Choose a baseline, workload and waiting limit. Press **Reset with these settings**, then **Start**. Use **Pause** or **Next round** to inspect the results. The starvation example makes the waiting override easy to see.

If dependencies are missing, install the web extras with `python -m pip install -e ".[web]"`.

The sidebar also includes **Gavel vs WaitGuard**. It has four ready-made experiments, two flowcharts, input and output explanations, teaching code, and links to the original Gavel implementation. The experiment uses the local Gavel-inspired baseline.

The **WaitGuard Plus** page adds experimental scheduling rules, animated GPU
replays for the four original examples, additional stress tests and feature
comparisons. See [the lab guide](docs/WAITGUARD_PLUS.md) for details and limits.
