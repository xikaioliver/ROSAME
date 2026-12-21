"""
Latent values for unknown propositions, learned jointly with the action model.

A state gives every proposition a probability (1 known true, 0 known false, between for an uncertain
observation) or none (unknown, NaN in an encoded state). LatentStates keeps the known probabilities
as data and gives every unknown entry a learnable value, sigmoid(logit):

    latent = LatentStates(states)          # states [B, T + 1, P], NaN where unknown
    S = latent()                           # known probabilities where given, learned values elsewhere
    opt = torch.optim.Adam([{"params": model.parameters(), "lr": 1e-3},
                            {"params": latent.parameters(), "lr": 0.05}])

Gradients of every loss term reach the unknown entries only; known values never change. A latent
value is shared by the transitions around it (the state after one action is the state before the
next) and by the negative examples at that state, so batches must contain whole traces: sample
traces, never individual transitions. reset() re-initialises the values, e.g. when new evidence
such as negative examples arrives in continual learning (values fitted to an earlier model can
otherwise trap training).
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class LatentStates(nn.Module):
    """States [B, T + 1, P] with learnable values where the given states are NaN (unknown).
    Padding must be a number (e.g. 0), not NaN. Values start near 0.5 (logits ~ N(0, init_std))."""

    def __init__(self, states: torch.Tensor, init_std: float = 0.1):
        super().__init__()
        unknown = torch.isnan(states)
        self.init_std = init_std
        self.register_buffer("unknown", unknown)
        self.register_buffer("known_values", torch.nan_to_num(states.float(), nan=0.0))
        self.logits = nn.Parameter(torch.zeros(states.shape, device=states.device).normal_(0, init_std))

    @property
    def num_unknown(self) -> int:
        return int(self.unknown.sum())

    def forward(self) -> torch.Tensor:
        """[B, T + 1, P]: the known probabilities, and sigmoid(logit) where unknown."""
        return torch.where(self.unknown, torch.sigmoid(self.logits), self.known_values)

    @torch.no_grad()
    def reset(self, optimizer: Optional[torch.optim.Optimizer] = None) -> None:
        """Re-initialise the latent values; with `optimizer`, also clear its statistics for them."""
        self.logits.normal_(0, self.init_std)
        if optimizer is not None:
            optimizer.state.pop(self.logits, None)
