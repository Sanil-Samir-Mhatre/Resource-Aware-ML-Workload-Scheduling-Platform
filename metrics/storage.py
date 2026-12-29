"""SQLite storage for immutable run records and comparison exports."""
import csv
import hashlib
import io
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from metrics.compute import compute, DIRECTION, change

VERSION = "0.1.0"

def code_version():
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for folder in ("core", "sim", "metrics", "controller"):
        for path in sorted((root / folder).rglob("*.py")):
            digest.update(str(path.relative_to(root)).replace("\\", "/").encode())
            digest.update(path.read_bytes())
    return VERSION + "+" + digest.hexdigest()[:12]

class Store:
    def __init__(self, path="results/runs.sqlite"):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY, created TEXT NOT NULL, scheduler TEXT NOT NULL,
                seed INTEGER, config TEXT NOT NULL, version TEXT NOT NULL,
                metrics TEXT NOT NULL, events TEXT NOT NULL, status TEXT NOT NULL)""")

    def connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def save(self, run, seed, config):
        return self.save_record(run.name, seed, config, dict(metrics=compute(run),
            events=run.events, status="complete" if run.done else "partial"))

    def save_record(self, scheduler, seed, config, record):
        with self.connect() as db:
            cursor = db.execute("INSERT INTO runs(created,scheduler,seed,config,version,metrics,events,status) VALUES(?,?,?,?,?,?,?,?)",
                (datetime.now(timezone.utc).isoformat(), scheduler, seed, json.dumps(config, sort_keys=True),
                 code_version(), json.dumps(record["metrics"]), json.dumps(record["events"]),
                 record.get("status", "complete")))
            return cursor.lastrowid

    def list(self):
        with self.connect() as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("SELECT id,created,scheduler,seed,config,version,metrics,status FROM runs ORDER BY id DESC").fetchall()
        return [{**dict(r), "config": json.loads(r["config"]), "metrics": json.loads(r["metrics"])} for r in rows]

    def get(self, run_id):
        with self.connect() as db:
            db.row_factory = sqlite3.Row
            row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(run_id)
        return {**dict(row), **{k: json.loads(row[k]) for k in ("config", "metrics", "events")}}

def comparison_csv(rows):
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["scheduler", "metric", "value", "direction"])
    for name, metrics in rows:
        for key, direction in DIRECTION.items():
            writer.writerow([name, key, metrics[key], direction])
    return out.getvalue()

def summary(rows, baseline=None):
    if not rows:
        return "# Comparison summary\n\nNo runs.\n"
    primary = next((i for i, (name, _) in enumerate(rows) if name == "waitguard"), 0)
    other = next((i for i, (name, _) in enumerate(rows) if name == baseline and i != primary),
                 next((i for i in range(len(rows)) if i != primary), primary))
    ours, base = rows[primary][1], rows[other][1]
    lines = ["# Comparison summary", "", "Simulated or recorded run values. Live values are so far.", "",
             f"| Metric | {rows[primary][0]} | {rows[other][0]} | Change | Direction |",
             "|---|---:|---:|---|---|"]
    for key in ("avg_completion", "max_wait", "starved", "utilisation", "throughput", "finish_fairness"):
        c = change(ours[key], base[key], DIRECTION[key])
        unit = "%" if c["unit"] == "%" else " difference"
        lines.append(f"| {key} | {ours[key]:.3f} | {base[key]:.3f} | {c['value']:+.2f}{unit} {c['verdict']} | {c['direction']} is better |")
    lines.extend(["", "A single run is a demonstration. Use a multi-seed report for evidence."])
    return "\n".join(lines) + "\n"

def segment_summary(segments):
    lines = ["# Switch demonstration", "", "Segments begin with different cluster states and are not directly comparable.", ""]
    for s in segments:
        m = s["metrics"]
        lines.append(f"- {s['scheduler']} · {s['start']:.1f}–{s['end']:.1f}s · "
                     f"{m['completed']} completed · mean completion {m['avg_completion']:.2f}s · "
                     f"maximum wait {m['max_wait']:.2f}s")
    return "\n".join(lines) + "\n"
