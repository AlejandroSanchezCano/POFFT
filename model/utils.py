"""
===============================================================================
Title:      Utils
Outline:    Utility functions for the models:
            - encode: Encodes input sequences using a given encoder.
Author:     Alejandro Sánchez Cano
Date:       07/10/2026
===============================================================================
"""

# Built-in modules
import contextlib

# Third-party modules
import torch
from torch import nn
from torchtyping import TensorType

def encode(
    encoder: nn.Module,
    inputs: tuple
) -> TensorType["batch", "seq_len", "hidden_size"]:
    '''
    Encode the input sequences using the given encoder.

    Parameters
    ----------
    encoder : nn.Module
        The encoder model to use for encoding the input sequences.
    
    inputs : tuple
        Model inputs.
    
    Returns
    -------
    TensorType["batch", "seq_len", "hidden_size"]
        Encoded representations of the input sequences.
    '''
    # Choose context manager
    is_frozen = not any(param.requires_grad for param in encoder.parameters())
    grad_context = torch.no_grad if is_frozen else contextlib.nullcontext
    
    # Forward pass through the encoder
    with grad_context():
        output = encoder(*inputs)

    return output.last_hidden_state