# Example simulated results

These files were generated locally on 28 December 2026 using code version `0.1.0+83f08557686a`.

```powershell
python -m experiments.report --seeds 10 --policies efficiency waitguard --output results/final-report
python -m experiments.sweep --output results/final-sweep.csv
```

The report uses seeded synthetic jobs, the default virtual cluster and a 300-second waiting limit. `summary.csv` contains the mean and sample standard deviation over ten seeds. `seeds.csv` contains individual runs. `sweep.csv` and `sweep.svg` show the waiting-limit sweep and memory-filter ablation. Decision times are wall-clock measurements and will vary on rerun.

These are simulated results. They do not establish performance on a real GPU cluster.
