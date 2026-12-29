"""Measure a training step on a real device. No synthetic measurements are emitted."""
import argparse
import json
import time
import sqlite3
from pathlib import Path
from jobsdk.checkpoint import atomic_json

def profile(step, device="cuda", warmup=5, steps=20):
    import torch
    if steps < 1 or warmup < 0:
        raise ValueError("Invalid profiling length")
    cuda = str(device).startswith("cuda")
    for _ in range(warmup):
        step()
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for _ in range(steps):
        step()
    if cuda:
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    return dict(iterations_per_second=steps/elapsed, peak_memory_gib=(
        torch.cuda.max_memory_allocated(device)/1024**3 if cuda else 0),
        device=torch.cuda.get_device_name(device) if cuda else str(device),
        source="measured", memory_scope="pytorch peak allocated", steps=steps, seconds=elapsed)

class ProfileStore:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS profiles(model TEXT, batch INTEGER, gpu TEXT, data TEXT, PRIMARY KEY(model,batch,gpu))")

    def put(self, model, batch, gpu, result):
        with sqlite3.connect(self.path) as db:
            db.execute("INSERT OR REPLACE INTO profiles VALUES(?,?,?,?)",
                       (model, batch, gpu, json.dumps(result)))

    def get(self, model, batch, gpu):
        with sqlite3.connect(self.path) as db:
            row = db.execute("SELECT data FROM profiles WHERE model=? AND batch=? AND gpu=?",
                             (model, batch, gpu)).fetchone()
        return json.loads(row[0]) if row else None

def main():
    import torch
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--factory", help="module:function returning a zero-argument training step")
    p.add_argument("--cache")
    p.add_argument("--model", default="example-linear")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--force", action="store_true", help="Replace a cached measurement")
    args = p.parse_args()
    gpu_name = torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else args.device
    cache = ProfileStore(args.cache) if args.cache else None
    cached = cache.get(args.model, args.batch, gpu_name) if cache and not args.force else None
    if cached is not None:
        atomic_json(args.output, cached)
        print(json.dumps(cached, indent=2))
        return
    if args.factory:
        import importlib
        module, function = args.factory.split(":", 1)
        step = getattr(importlib.import_module(module), function)(args.device, args.batch)
    else:
        model = torch.nn.Linear(128, 128).to(args.device)
        x = torch.randn(args.batch, 128, device=args.device)
        def step():
            model.zero_grad()
            model(x).square().mean().backward()
    result = profile(step, args.device)
    atomic_json(args.output, result)
    if cache:
        cache.put(args.model, args.batch, result["device"], result)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
