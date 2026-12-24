"""Create a short, clearly labeled walkthrough of the measured report."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import textwrap

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

parser = argparse.ArgumentParser()
parser.add_argument("--results", default="results")
parser.add_argument("--output", default="demo")
args = parser.parse_args()
results, out = Path(args.results), Path(args.output)
summary = json.loads((results / "summary.json").read_text())
assert summary["complete"]
out.mkdir(parents=True, exist_ok=True)
width, height = 1440, 900


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    import matplotlib
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)


def frame(title, subtitle):
    img = Image.new("RGB", (width, height), "#f3f5f7")
    draw = ImageDraw.Draw(img)
    draw.text((48, 24), "JOULESEARCH  /  MEASURED RESULTS WALKTHROUGH", font=font(18, True), fill="#126d64")
    draw.text((48, 62), title, font=font(36, True), fill="#162534")
    draw.text((48, 113), subtitle, font=font(20), fill="#536475")
    draw.line((48, 155, width-48, 155), fill="#c9d4dc", width=2)
    draw.text((48, 858), "GTX 1060 6 GB  |  GPU-board estimates  |  Results are specific to this experiment", font=font(18), fill="#536475")
    return img


scenes = []
intro = frame("Can selective precision reduce GPU energy?", "A local research prototype, evaluated against static quantized search.")
draw = ImageDraw.Draw(intro)
lines = ["4-bit base + 4-bit residual codes", "Packed C++/CUDA scoring with a NumPy reference", "Complete GloVe and SIFT databases", "8,000 held-out quality queries per dataset", "Five randomized energy rounds per method and batch size"]
for i, line in enumerate(lines):
    draw.text((80, 225+i*90), line, font=font(30), fill="#162534")
scenes.append((intro, 5))

for g in summary["groups"]:
    c = g["comparison"]
    r = next(r for r in g["rows"] if r["method"] == "energy")
    title = f"{g['dataset']}  |  batch {g['batch_size']}"
    subtitle = f"Energy rule: {c['memory_ratio']:.2f}x index compression; {r['recall_at_10']*100:.2f}% recall; {r['energy_mean_joules_per_query']:.3f} J/query"
    img = frame(title, subtitle)
    chart = Image.open(results / "figures" / f"{g['dataset']}-b{g['batch_size']}.png").convert("RGB")
    chart.thumbnail((1100, 650), Image.Resampling.LANCZOS)
    img.paste(chart, ((width-chart.width)//2, 175))
    scenes.append((img, 7))

run = subprocess.run([sys.executable, str(Path(__file__).with_name("demo.py")), "--output", str(out / "demo-index.npz")], capture_output=True, text=True, check=True)
(out / "api-demo.json").write_text(run.stdout, encoding="utf-8")
api = json.loads(run.stdout)
img = frame("Runnable local API demonstration", "CPU correctness demo; uncalibrated coefficients; no performance claim.")
draw = ImageDraw.Draw(img)
code = ["index = build(vectors, 'cosine', Config(backend='cpu'))", "result = index.search(queries, k=10, mode='energy')", "index.save('index.npz')", "restored = load('index.npz')", "", f"Vectors: {api['vectors']:,}  |  Dimensions: {api['dimensions']}", f"Index arrays: {api['index_bytes']:,} bytes", f"First query IDs: {api['first_query_neighbors']}", "Saved-index search verified: PASS"]
for i, line in enumerate(code):
    draw.text((60, 220+i*58), line, font=font(24), fill="#162534")
scenes.append((img, 7))

img = frame("The evidence decides the outcome", "Read results/report.html for all comparisons, configurations and limitations.")
draw = ImageDraw.Draw(img)
verdict = "The numerical targets were met in every tested workload." if summary["all_targets_pass"] else "The joint quality, energy and latency targets were not met in every workload."
content = [verdict, "Compression savings and energy savings are different claims.", "Novelty and superiority over production ANN systems remain unestablished.", "The package retains failed targets, raw power traces and reproducible code."]
y = 220
for text in content:
    for line in textwrap.wrap(text, 68):
        draw.text((70, y), line, font=font(29), fill="#162534");y += 46
    y += 34
scenes.append((img, 7))

video = out / "JouleSearch-demo.mp4"
fps = 8
with imageio.get_writer(video, fps=fps, codec="libx264", quality=8, macro_block_size=2, ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "2"]) as writer:
    for image, seconds in scenes:
        for _ in range(seconds*fps): writer.append_data(np.asarray(image))
intro.save(out / "poster.png")
(out / "README.txt").write_text("JouleSearch-demo.mp4 is a recorded-results walkthrough generated from the completed study, not a live GPU benchmark recording.\nRun python scripts/demo.py for a functional CPU demonstration, or add --cuda after building the extension.\n", encoding="utf-8")
print(json.dumps({"video":str(video),"duration_seconds":sum(s for _,s in scenes),"width":width,"height":height}))
