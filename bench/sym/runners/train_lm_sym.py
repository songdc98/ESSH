import runpy
import sys
from pathlib import Path
import torch
torch.backends.cuda.enable_cudnn_sdp(False)
TRAIN = Path(__file__).resolve().parents[3] / 'train/train_lm.py'
sys.argv = [str(TRAIN)] + sys.argv[1:]
runpy.run_path(str(TRAIN), run_name='__main__')
