"""Convert a local Microsoft Philly job log into a profiled simulation trace.

Model identities and iterations are inferred using an explicit reference GPU.
The source log does not contain per-model GPU throughput or memory.
"""
import argparse
import json
import random
from datetime import datetime
from pathlib import Path
from profiler.published import solo_rates

def stream_objects(path):
    decoder = json.JSONDecoder()
    with open(path, encoding="utf-8-sig") as f:
        buf = ""
        eof = False
        while True:
            buf = buf.lstrip(" \t\r\n,[]")
            if not buf and eof:
                return
            try:
                obj, end = decoder.raw_decode(buf)
            except json.JSONDecodeError:
                if eof:
                    if buf.strip(" \t\r\n,[]"):
                        raise ValueError("Invalid JSON in Philly log")
                    return
                chunk = f.read(65536)
                eof = not chunk
                buf += chunk
                continue
            if not isinstance(obj, dict):
                raise ValueError("Expected job objects")
            yield obj
            buf = buf[end:]

def convert(path, seed, memory, limit=100, reference="v100"):
    if memory <= 0 or limit < 1:
        raise ValueError("Memory and limit must be positive")
    rates = solo_rates()
    models = sorted(rates)
    rng = random.Random(seed)
    rows = []
    for job in stream_objects(path):
        if job.get("status") != "Pass" or not job.get("attempts"):
            continue
        attempts = job["attempts"]
        detail = attempts[-1].get("detail", [])
        gpu_count = sum(len(d.get("gpus", [])) for d in detail)
        if gpu_count != 1:
            continue
        try:
            arrival = datetime.fromisoformat(job["submitted_time"])
            duration = sum((datetime.fromisoformat(a["end_time"]) -
                            datetime.fromisoformat(a["start_time"])).total_seconds() for a in attempts)
        except (KeyError, ValueError, TypeError):
            continue
        if duration <= 0:
            continue
        model = rng.choice(models)
        rows.append(dict(id=job["jobid"], arrival=arrival.timestamp(),
                         iterations=duration*rates[model][reference], gpus=1,
                         memory=memory, throughput=rates[model]))
        if len(rows) >= limit:
            break
    if rows:
        origin = min(r["arrival"] for r in rows)
        for row in rows:
            row["arrival"] -= origin
    return rows

def main():
    p = argparse.ArgumentParser()
    p.add_argument("job_log")
    p.add_argument("output")
    p.add_argument("--memory", type=float, required=True, help="Assumed GiB per job")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--reference", choices=["k80", "p100", "v100"], default="v100")
    a = p.parse_args()
    rows = convert(a.job_log, a.seed, a.memory, a.limit, a.reference)
    Path(a.output).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Converted {len(rows)} single-GPU jobs")

if __name__ == "__main__":
    main()
