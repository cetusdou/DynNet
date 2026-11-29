"""Small dataset loaders used by the examples."""

from pathlib import Path

import numpy as np
import torch


def load_misa_data(path=None):
    if path is None:
        path = Path(__file__).resolve().parents[1] / 'data' / 'MISA_TS' / 'MISA_TS2.npy'
    data = np.load(path)
    if data.ndim != 3 or data.shape[0] != 2:
        raise ValueError('MISA data must have shape (2 genes, time points, cells).')
    grn = torch.tensor([[1, -1], [-1, 1]])
    y0 = torch.as_tensor(data[:, 0, :].T.copy(), dtype=torch.float32)
    yf = torch.as_tensor(data[:, -1, :].T.copy(), dtype=torch.float32)
    return data, grn, y0, yf
