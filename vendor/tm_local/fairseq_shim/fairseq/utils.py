"""Minimal fairseq.utils used by Transformer-M (pure torch)."""

import torch
import torch.nn.functional as F
from torch import nn


def softmax(x, dim: int, onnx_trace: bool = False):
    """Same as fairseq.utils.softmax."""
    if onnx_trace:
        return F.softmax(x.float(), dim=dim)
    return F.softmax(x, dim=dim, dtype=torch.float32)


def get_activation_fn(activation: str):
    """Same as fairseq.utils.get_activation_fn (gelu path only, pure torch)."""
    if activation == "relu":
        return F.relu
    elif activation == "gelu":
        # fairseq's gelu casts to float then back; torch GELU is equivalent
        def gelu(x):
            return F.gelu(x.float()).type_as(x)

        return gelu
    elif activation == "tanh":
        return torch.tanh
    elif activation == "linear":
        return lambda x: x
    else:
        raise RuntimeError(f"--activation-fn {activation} not supported")


def get_available_activation_fns():
    return ["relu", "gelu", "tanh", "linear"]


def safe_hasattr(obj, k):
    """Returns True if the given key exists and is not None."""
    return getattr(obj, k, None) is not None


def deprecation_warning(message, stacklevel=3):
    import warnings

    warnings.warn(message, stacklevel=stacklevel)


def relu_squared(x: torch.Tensor):
    return F.relu(x).pow(2)
