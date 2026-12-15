import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.training.train_robust import fit_robust
if __name__=='__main__': fit_robust()
