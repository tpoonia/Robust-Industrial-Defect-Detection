import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.evaluation.evaluate_baseline import evaluate
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='data/raw/mvtec_ad');p.add_argument('--checkpoint',default='models/baseline/bottle/patchcore_bottle.pt');p.add_argument('--device',default=None);a=p.parse_args();evaluate(a.root,a.checkpoint,a.device)
