"""Small dependency-free SVG plots for reproducible experiment outputs."""
from collections import defaultdict
from html import escape
from statistics import mean

def sweep_plot(rows, path):
    labels = ["5", "10", "20", "40", "off"]
    colors = {"efficiency": "#2563eb", "fairness": "#b45309"}
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="800" height="620" viewBox="0 0 800 620">',
             '<rect width="800" height="620" fill="white"/>',
             '<g font-family="Arial,sans-serif" fill="#172033">']
    for panel, metric in enumerate(("avg_completion", "max_wait")):
        top = 35 + panel * 290
        data = defaultdict(list)
        for row in rows:
            if row["memory_filter"]:
                key = str(row["w_max_rounds"]) if row["w_max_rounds"] is not None else "off"
                data[row["objective"], key].append(row[metric])
        maximum = max((mean(v) for v in data.values()), default=1) or 1
        parts.append(f'<text x="60" y="{top}" font-size="18">{escape(metric)} (seconds)</text>')
        parts.append(f'<path d="M 60 {top+15} V {top+220} H 750" fill="none" stroke="#64748b"/>')
        for fraction in (0, .5, 1):
            y = top + 220 - 190 * fraction
            parts.append(f'<text x="54" y="{y+4:.1f}" text-anchor="end" font-size="11">{maximum*fraction:.0f}</text>')
        for i, label in enumerate(labels):
            x = 80 + i * 160
            parts.append(f'<text x="{x}" y="{top+240}" text-anchor="middle">{label}</text>')
        for objective, color in colors.items():
            points = []
            for i, label in enumerate(labels):
                if (objective, label) in data:
                    x, y = 80+i*160, top+220-190*mean(data[objective,label])/maximum
                    points.append(f"{x},{y:.1f}")
                    parts.append(f'<circle cx="{x}" cy="{y:.1f}" r="4" fill="{color}"/>')
            parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<text x="400" y="{top+260}" text-anchor="middle">W_max (rounds)</text>')
    parts.append('<text x="560" y="612" fill="#2563eb">Efficiency</text><text x="660" y="612" fill="#b45309">Fairness</text></g></svg>')
    path.write_text("".join(parts), encoding="utf-8")
