import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from joulesearch.experiment import study

p=argparse.ArgumentParser()
p.add_argument("--data",required=True)
p.add_argument("--indexes",required=True)
p.add_argument("--results",required=True)
p.add_argument("--dataset",action="append")
a=p.parse_args()
study(a.data,a.indexes,a.results,datasets=a.dataset)
