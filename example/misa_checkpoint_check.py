"""Quickly check the released MISA data and checkpoint without training."""

from pathlib import Path

import torch

from models.dynnet import DynNet_Hard
from utils.load_data import load_misa_data
from utils.solver import euler_solver_sde


root = Path(__file__).resolve().parents[1]
_, grn, y0, yf = load_misa_data()
model = DynNet_Hard(0.1, 0.2, grn)
checkpoint = root / 'models' / 'checkpoints' / 'MISA_MS' / 'MISA_TS.pth'
model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
model.eval()
with torch.no_grad():
    simulated = euler_solver_sde(model, y0, num_steps=10)[-1]
print('MISA initial, observed final, simulated:', y0.shape, yf.shape, simulated.shape)
print('Finite simulated values:', bool(torch.isfinite(simulated).all()))
