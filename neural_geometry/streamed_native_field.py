"""Diagnostic 32,768-point streaming control for the native float32 SIREN."""
import torch
from torch import nn


POINT_CHUNK = 32768


class StreamedNativeField(nn.Module):
    def __init__(self, field):
        super().__init__()
        self.field = field

    @torch.no_grad()
    def forward(self, x):
        if x.dtype != torch.float32 or x.ndim < 1 or x.shape[-1] != 3:
            raise ValueError("Expected float32 points with three coordinates")
        leading = x.shape[:-1]
        flat = x.reshape(-1, 3)
        output = torch.empty((*leading, 1), dtype=x.dtype, device=x.device)
        output_flat = output.reshape(-1, 1)
        for start in range(0, len(flat), POINT_CHUNK):
            stop = min(start + POINT_CHUNK, len(flat))
            block = self.field(flat[start:stop])
            output_flat[start:stop].copy_(block)
            del block
        return output
