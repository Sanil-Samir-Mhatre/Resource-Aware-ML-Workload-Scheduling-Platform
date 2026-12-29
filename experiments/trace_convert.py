"""Convert a local trace with explicit profile data into the platform format.

Column names and time units vary by trace release. No throughput is inferred.
"""
import argparse
import csv
import json

def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("profiles", help="JSON object mapping job ID to throughput and memory")
    p.add_argument("output")
    p.add_argument("--id-column", default="jobid")
    p.add_argument("--arrival-column", default="submission_time")
    p.add_argument("--duration-column", default="duration")
    p.add_argument("--gpus-column", default="num_gpu")
    p.add_argument("--seconds-per-unit", type=float, default=1)
    a = p.parse_args()
    with open(a.profiles, encoding="utf-8") as f:
        profiles = json.load(f)
    with open(a.trace, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows: raise ValueError("Empty trace")
    origin = min(float(r[a.arrival_column]) for r in rows)
    output = []
    for r in rows:
        jid = r[a.id_column]
        profile = profiles[jid]
        # Iterations are supplied by the profile, or derived from the stated
        # reference throughput and observed duration.
        iterations = profile.get("iterations")
        if iterations is None:
            iterations = float(r[a.duration_column])*a.seconds_per_unit*profile["reference_rate"]
        output.append(dict(id=jid, arrival=(float(r[a.arrival_column])-origin)*a.seconds_per_unit,
            iterations=iterations, gpus=int(r[a.gpus_column]), memory=profile["memory"],
            throughput=profile["throughput"]))
    with open(a.output, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

if __name__ == "__main__":
    main()
