"""Create a clearly labeled walkthrough of measured v2 results, not a live run."""
import argparse,json,textwrap
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib
from joulesearch import build,load

p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();summary=json.loads((a.results/'summary.json').read_text());assert summary['validation']['passed']
a.output.mkdir(parents=True,exist_ok=True)
def font(size,bold=False):return ImageFont.truetype(str(Path(matplotlib.get_data_path())/'fonts/ttf'/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')),size)
def frame(title,subtitle):
    img=Image.new('RGB',(1440,900),'#f2f5f6');d=ImageDraw.Draw(img)
    d.text((48,25),'JOULESEARCH V2 / MEASURED RESULTS WALKTHROUGH',font=font(18,True),fill='#087d75')
    d.text((48,65),title,font=font(36,True),fill='#1a2b37')
    d.text((48,120),subtitle,font=font(20),fill='#536b7a');d.line((48,165,1392,165),fill='#bacbd4',width=2)
    d.text((48,858),'GTX 1060 6 GB | GPU-board estimates | Fresh confirmation, no novelty claim',font=font(18),fill='#536b7a')
    return img
scenes=[]
img=frame('From database-wide work to a compact shortlist','The original negative result remains part of the evidence.');d=ImageDraw.Draw(img)
for i,line in enumerate(['Profile the scoring and selection stages','Scan packed base codes with query reuse','Select only the requested candidate IDs','Refine and rank the compact shortlist','Compare against improved static baselines']):d.text((80,220+i*105),line,font=font(31),fill='#1a2b37')
scenes.append((img,7))
for group in summary['groups']:
    c=group['comparison'];r=next(x for x in group['rows'] if x['method']=='shortlist')
    img=frame(f"{group['dataset']} | batch {group['batch']}",f"Recall {100*r['recall']:.2f}% | {r['energy']:.3f} J/query | {c['compression']:.2f}x smaller GPU index")
    chart=Image.open(a.results/'figures'/f"{group['dataset']}-b{group['batch']}.png").convert('RGB');chart.thumbnail((1330,525),Image.Resampling.LANCZOS);img.paste(chart,((1440-chart.width)//2,195))
    d=ImageDraw.Draw(img);message=f"{abs(c['energy_saving'])*100:.1f}% {'less' if c['energy_saving']>=0 else 'more'} energy versus {c['baseline']}."
    d.text((65,720),message,font=font(26,True),fill='#087d75' if c['energy_saving']>=.1 else '#ac4828')
    d.text((65,765),'872 fresh quality queries; 128 matched power queries; five randomized rounds.',font=font(23),fill='#536b7a')
    scenes.append((img,7))
rng=np.random.default_rng(42);ix=build(rng.normal(size=(4096,100)));q=rng.normal(size=(4,100));result=ix.search(q,mode='shortlist',shortlist=256)
ix.save(a.output/'demo-index.npz');restored=load(a.output/'demo-index.npz');check=restored.search(q,mode='shortlist',shortlist=256)
assert np.array_equal(result.ids,check.ids)
(a.output/'api-demo.json').write_text(json.dumps({'vectors':4096,'dimensions':100,'mode':'shortlist','shortlist':256,'saved_index_verified':True,'first_query_ids':result.ids[0].tolist()},indent=2))
img=frame('Runnable API, preserved evidence','CPU correctness demo; the charts show separately measured GPU results.');d=ImageDraw.Draw(img)
lines=['index = load("index.npz", backend="cuda")','result = index.search(queries, k=10,','                      mode="shortlist", shortlist=256)','','Use the matching frozen setting to reproduce a result.','Inspect results/report.html for all workloads and limits.','Saved-index correctness demo: PASS']
for i,line in enumerate(lines):d.text((65,230+i*68),line,font=font(25),fill='#1a2b37')
scenes.append((img,7))
video=a.output/'JouleSearch-v2-demo.mp4'
with imageio.get_writer(video,fps=8,codec='libx264',quality=8,macro_block_size=2,ffmpeg_params=['-pix_fmt','yuv420p','-movflags','+faststart','-threads','2']) as writer:
    for img,seconds in scenes:
        for _ in range(seconds*8):writer.append_data(np.asarray(img))
scenes[0][0].save(a.output/'poster.png')
(a.output/'README.txt').write_text('This is a walkthrough of measured results, not a live GPU benchmark recording. The final API scene is backed by a CPU saved-index correctness check.\n')
print(json.dumps({'video':str(video),'duration_seconds':sum(s for _,s in scenes),'size':[1440,900]}))
