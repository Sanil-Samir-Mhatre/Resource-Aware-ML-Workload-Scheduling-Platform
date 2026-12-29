"""Render a short GIF from real simulator events for presentations."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from sim.compare import Comparison
from sim.enhanced_workloads import ALL_SCENARIOS, workload

NAMES = ("Gavel-inspired", "WaitGuard", "WaitGuard+")
POLICIES = ("efficiency", "waitguard", "waitguard_plus")


def font(size, bold=False):
    name = "arialbd.ttf" if bold else "arial.ttf"
    try:
        return ImageFont.truetype(str(Path("C:/Windows/Fonts") / name), size)
    except OSError:
        return ImageFont.load_default(size=size)


def render(key, output, frames=90):
    nodes, jobs = workload(key)
    settings = ALL_SCENARIOS[key]
    comparison = Comparison(nodes, jobs, POLICIES, round_seconds=30,
                            w_max=settings["w_rounds"] * 30,
                            checkpoint_seconds=settings["cost"]).run(4000)
    if not comparison.done:
        raise RuntimeError("Simulation did not finish")
    end = max(r.history[-1]["time"] for r in comparison.runs)
    focus = "C" if any(j.id == "C" for j in jobs) else (
        "large-4" if any(j.id == "large-4" for j in jobs) else jobs[0].id)
    profile = next(j for j in jobs if j.id == focus)
    title, body, small = font(27, True), font(17), font(13)
    images = []
    for frame in range(frames):
        time = min(end, round((end * frame / max(1, frames - 1)) / 30) * 30)
        image = Image.new("RGB", (1100, 590), "#f1f5f9")
        draw = ImageDraw.Draw(image)
        draw.text((22, 15), "WaitGuard scheduling replay", font=title, fill="#0f172a")
        draw.text((22, 52), f"{settings['title']}     |     Clock {time:.0f}s / {end:.0f}s",
                  font=body, fill="#334155")
        for lane, run in enumerate(comparison.runs):
            x = 20 + lane * 355
            draw.rounded_rectangle((x, 90, x + 342, 560), 14, fill="white", outline="#cbd5e1")
            draw.text((x + 14, 104), NAMES[lane], font=font(20, True), fill="#0f172a")
            index = int(time // 30)
            decision = run.decisions[index] if index < len(run.decisions) else {}
            active = {e["job"]: e["state"] for e in run.events if e["start"] <= time < e["end"]}
            slots = {gpu: job for job, group in decision.get("placements", {}).items()
                     if active.get(job) == "running" for gpu in group}
            held = {gpu: r["job"] for r in decision.get("reservations", []) for gpu in r["gpus"]}
            y = 139
            for node in nodes:
                draw.text((x + 14, y), f"{node.id}  /  {node.gpu_type}", font=small, fill="#475569")
                y += 20
                width = min(76, 306 // node.count)
                for i in range(node.count):
                    gpu = f"{node.id}/{i}"
                    label, color, ink = ((slots[gpu], "#bbf7d0", "#166534") if gpu in slots else
                                         ("Hold", "#fde68a", "#92400e") if gpu in held else
                                         ("Free", "#e2e8f0", "#475569"))
                    left = x + 14 + i * (width + 3)
                    draw.rounded_rectangle((left, y, left + width - 3, y + 39), 6, fill=color)
                    draw.text((left + 4, y + 2), f"GPU {i}", font=small, fill=ink)
                    draw.text((left + 4, y + 19), label[:12], font=small, fill=ink)
                y += 48
            finished = sum(s.finish is not None and s.finish <= time for s in run.states.values())
            y = max(y + 4, 295)
            draw.text((x + 14, y), f"Finished {finished} / {len(jobs)}", font=body, fill="#0f172a")
            y += 30
            waiting = sum(s.admitted is not None and s.admitted <= time
                          and (s.finish is None or s.finish > time)
                          and active.get(s.job.id) not in ("running", "checkpointing")
                          for s in run.states.values())
            draw.text((x + 14, y), f"Waiting {waiting}", font=body, fill="#334155")
            y += 34
            progress = sum(max(0, min(time, e["end"]) - e["start"]) *
                           profile.throughput.get(e["gpu_type"], 0)
                           for e in run.events if e["job"] == focus and e["state"] == "running")
            fraction = min(1, progress / profile.iterations)
            draw.text((x + 14, y), f"Job {focus}  -  {fraction:.0%} done", font=body, fill="#0f172a")
            y += 26
            draw.rounded_rectangle((x + 14, y, x + 326, y + 12), 5, fill="#e2e8f0")
            if fraction > 0:
                draw.rounded_rectangle((x + 14, y, x + 14 + 312 * fraction, y + 12), 5, fill="#16a34a")
        draw.text((22, 568), "Green = running    Amber = reserved    Grey = free",
                  font=small, fill="#475569")
        images.append(image)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(output, save_all=True, append_images=images[1:], duration=130, loop=0,
                   optimize=True, disposal=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=ALL_SCENARIOS, default="packing")
    parser.add_argument("--output", default="results/waitguard-replay.gif")
    parser.add_argument("--frames", type=int, default=90)
    args = parser.parse_args()
    render(args.case, args.output, args.frames)
