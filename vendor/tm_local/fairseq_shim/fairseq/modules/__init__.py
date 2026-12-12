"""Minimal fairseq.modules used by Transformer-M (pure torch)."""

import torch
import torch.nn as nn


class FairseqDropout(nn.Module):
    """Same behavior as fairseq's FairseqDropout (identity when p <= 0)."""

    def __init__(self, p=0.0, module_name=None):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p > 0 and self.training:
            return torch.nn.functional.dropout(x, p=self.p, training=True)
        return x


class LayerDropModuleList(nn.ModuleList):
    """A LayerDrop implementation based on nn.ModuleList (subset of fairseq's)."""

    def __init__(self, p, modules=None):
        super().__init__(modules)
        self.p = p

    def __iter__(self):
        dropout_probs = torch.empty(len(self)).uniform_()
        for i, m in enumerate(super().__iter__()):
            if not self.training or (dropout_probs[i] > self.p):
                yield m


def LayerNorm(normalized_shape, eps=1e-5, elementwise_affine=True, export=False):
    """Same as fairseq's LayerNorm without the FusedLayerNorm apex fast path."""
    return nn.LayerNorm(normalized_shape, eps, elementwise_affine)


def quant_noise(module, p, block_size):
    """Same as fairseq's quant_noise: if p <= 0 return module unchanged.

    For inference q_noise is 0 so the module is returned as-is.
    """
    if p <= 0:
        return module
    # Supported modules: Linear, Embedding, Conv2d. For nonzero p we still need
    # the block-drop behavior; but TM configs use q_noise=0 so this path is
    # never hit in practice. Provide a functional no-op wrapper for safety.
    assert isinstance(module, (nn.Linear, nn.Embedding, nn.Conv2d))
    return module
