import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.evaluation.compare_models import compare
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='data/raw/mvtec_ad');p.add_argument('--baseline',default='models/baseline/bottle/patchcore_bottle.pt');p.add_argument('--robust',default='models/robust/bottle/patchcore_bottle_robust.pt');a=p.parse_args();compare(a.root,a.baseline,a.robust)
