"""
The ROSAME objective for padded batches of traces, with negative examples.

For a transition s1 --a--> s2 with grounded (pre, add, del) of a, per proposition (del is the
probability that a makes the fact false: deleted and not added, see rosame.model):

    prediction     (s1 * (1 - del) + (1 - s1) * add  -  s2)^2     the action predicts s2 from s1
    applicability  ((1 - s1) * pre)^2                              its preconditions hold in s1
    pre prior      prior_weight * [s1] * (1 - pre)^2               a fact true before: prefer "precondition"
    del prior      del_prior_weight * [1 - s1] * del^2             a fact false before: prefer "not deleted"
                   (del_prior="no_delete", the default), or
                   del_prior_weight * [(1 - s1)(1 - s2)] * (1 - del)^2
                                                                   a fact false before and after: prefer "deleted"
                   (del_prior="delete")

The priors resolve what the data cannot. Where a fact is true before an action, the data cannot tell
whether it is a precondition (the applicability term only sees facts false before), and the
precondition prior applies. Where a fact is false before, the data cannot tell whether the action
deletes it (deleting a false fact changes nothing), and the delete prior applies. The precondition
prior is conservative: an extra precondition only makes the action applicable in fewer states. The
default delete prior, "no_delete", is the mirror of the precondition prior: a delete without a
precondition is learned only where the data shows the fact true before and false after, so learned
models carry only data-supported deletes and stay close to hand-written ones. del_prior="delete"
resolves deletes the conservative way instead: extra deletes keep every state the model predicts a
subset of the real one, so plans valid under the learned model are valid in reality (sound, possibly
incomplete), at the cost of many deletes the data cannot rule out (and goals that become unreachable
where the data has gaps); it leaves out occurrences where the fact is added, which an add effect
explains. Each prior yields to evidence. A fact stays a precondition while the occurrences where
it is false before number fewer than prior_weight times those where it is true before (a share below
prior_weight / (1 + prior_weight)); with "no_delete", a delete is learned when the occurrences where
the fact is true before and deleted number more than del_prior_weight times those where it is false
before. The weights in brackets are evaluated without gradient: they decide where a prior applies
and never push the states (e.g. a perception network or latent state values).
conditional_prior=False gives ROSAME 0.3.0's precondition prior, applied at every occurrence:
prior_weight * (1 - pre)^2.

A negative example is an action a known NOT to be applicable in a state s. a is applicable only if
all its preconditions hold, so

    P(app) = prod_j (1 - pre_j * (1 - s_j))          and the loss is P(app)^2

with gradients to the model and to the state ("something required must be false here").

Normalisation (reduction "transition", the default): the transition terms are summed and divided by
the number of transitions, the negative terms summed and divided by the number of negatives, and
the two averages are added with weight negative_weight on the negatives. For a mini-batch, divide
by the counts *expected* for a batch of that size, num_transitions = N_pos * b / B and
num_negatives = N_neg * b / B (N_pos, N_neg: totals in the dataset; b, B: traces in the batch and in
the dataset; rosame.utils.expected_count computes them): every transition and every negative then
keeps the same weight whatever else is in its batch, the loss keeps the scale of a mean, and its
average over batches is the full-dataset loss. A kind of evidence absent from the data contributes
nothing (no division by zero).

Hyperparameters (paper notation in brackets):
    prior_weight       [lambda] weight of the precondition prior, default 0.2; 0 disables it
    del_prior_weight   weight of the delete prior, default 0.2; 0 disables it
    del_prior          "no_delete" (default) or "delete": the direction of the delete prior
    conditional_prior  True (default): priors weighted by the states as above; False: 0.3.0's
                       precondition prior at every occurrence (the delete prior stays conditional)
    negative_weight    weight of the negative examples' average relative to the transitions', default 1
    endpoint_weight    [gamma] extra weight of the terms that involve each trace's first state
                       (applicability of its first transition) and last state (prediction of its last
                       transition); default 1.0 (no extra weight)
    reduction          "transition" (default) as above, or "trace": each trace averaged over its own
                       T_b * P_b entries, then traces averaged (the paper's MSE; weights a transition by
                       1 / (T_b * P_b) when traces differ in size). Negatives are always averaged.

Only real entries count: padded propositions and steps (batch.prop_mask, batch.step_mask) are
excluded, and the priors are summed over the propositions the action touches.
"""
from __future__ import annotations

from typing import Dict, Optional, Union

import torch
import torch.nn as nn

from rosame.grounding import GroundedBatch

REDUCTIONS = ("transition", "trace")
DEL_PRIORS = ("delete", "no_delete")


def step_weights(step_mask: torch.Tensor, endpoint_weight: float, first: bool = True, last: bool = True) -> torch.Tensor:
    """[B, T]: 1 on real steps, 0 on masked ones, times endpoint_weight on each trace's first and/or
    last real step (squared on a single-step trace when both apply)."""
    w = step_mask.to(torch.get_default_dtype()).clone()
    if endpoint_weight == 1.0:
        return w
    T = step_mask.shape[1]
    idx = torch.arange(T, device=step_mask.device).expand_as(step_mask)
    rows = torch.nonzero(step_mask.any(1)).squeeze(1)
    if first:
        w[rows, torch.where(step_mask, idx, T).min(1).values[rows]] *= endpoint_weight
    if last:
        w[rows, torch.where(step_mask, idx, -1).max(1).values[rows]] *= endpoint_weight
    return w


def rosame_loss(pre: torch.Tensor, add: torch.Tensor, dele: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor,
                batch: GroundedBatch, *, prior_weight: float = 0.2, del_prior_weight: float = 0.2,
                del_prior: str = "no_delete", conditional_prior: bool = True, endpoint_weight: float = 1.0,
                reduction: str = "transition",
                num_transitions: Optional[float] = None,
                return_terms: bool = False) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
    """The ROSAME objective over the transitions of a batch. pre, add, dele: ROSAME(batch) outputs,
    [B, T, P]; s1, s2: states before and after each transition, [B, T, P], values in [0, 1]. See the
    module docstring for the hyperparameters. num_transitions (reduction "transition") overrides the
    normaliser: the dataset total for full-batch training split into chunks, or the expected count
    for a mini-batch. return_terms=True returns {"loss", "prediction", "applicability", "prior",
    "del_prior"} (each reduced the same way)."""
    if reduction not in REDUCTIONS:
        raise ValueError(f"reduction must be one of {REDUCTIONS}, got {reduction!r}")
    if del_prior not in DEL_PRIORS:
        raise ValueError(f"del_prior must be one of {DEL_PRIORS}, got {del_prior!r}")
    if not (s1.shape == s2.shape == pre.shape == add.shape == dele.shape):
        raise ValueError(f"shape mismatch: pre {tuple(pre.shape)}, s1 {tuple(s1.shape)}, s2 {tuple(s2.shape)}")
    batch = batch.to(pre.device)
    real = batch.step_mask[:, :, None] & batch.prop_mask[:, None, :]          # [B, T, P]
    zero = pre.new_zeros(())
    w = lambda **kw: step_weights(batch.step_mask, endpoint_weight, **kw).to(pre)[..., None]

    prediction = (s1 * (1 - dele) + (1 - s1) * add - s2).pow(2) * w(first=False)
    applicability = ((1 - s1) * pre).pow(2) * w(last=False)
    terms = {"prediction": torch.where(real, prediction, zero),
             "applicability": torch.where(real, applicability, zero)}
    touched = real & batch.touched() if (prior_weight or del_prior_weight) else None
    if prior_weight:
        weight = s1.detach() if conditional_prior else 1.0
        terms["prior"] = torch.where(touched, prior_weight * weight * (1 - pre).pow(2), zero)
    else:
        terms["prior"] = torch.zeros_like(pre)
    if del_prior_weight:
        weight = ((1 - s1) * (1 - s2) if del_prior == "delete" else 1 - s1).detach()
        target = (1 - dele) if del_prior == "delete" else dele
        terms["del_prior"] = torch.where(touched, del_prior_weight * weight * target.pow(2), zero)
    else:
        terms["del_prior"] = torch.zeros_like(pre)

    if reduction == "trace":
        count = real.sum((1, 2)).clamp_min(1)
        has = real.flatten(1).any(1)
        reduce = lambda x: (x.sum((1, 2)) / count)[has].mean() if bool(has.any()) else x.sum() * 0
    else:
        n = num_transitions if num_transitions is not None else batch.num_transitions
        reduce = lambda x: x.sum() / n if n else x.sum() * 0
    out = {k: reduce(v) for k, v in terms.items()}
    out["loss"] = out["prediction"] + out["applicability"] + out["prior"] + out["del_prior"]
    return out if return_terms else out["loss"]


def applicability_probability(pre: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
    """P(applicable) = prod_j (1 - pre_j (1 - s_j)) over the last dimension (propositions), computed
    in log space. pre, states: [..., P] -> [...]."""
    violated = (pre * (1 - states)).clamp(max=1 - 1e-6)
    return torch.exp(torch.log1p(-violated).sum(-1))


def negative_loss(pre: torch.Tensor, states: torch.Tensor, negatives: GroundedBatch, state_index: torch.Tensor, *,
                  num_negatives: Optional[float] = None) -> torch.Tensor:
    """Average of P(applicable)^2 over negative examples. pre: ROSAME(negatives) precondition output
    [B, M, P]; states: [B, T + 1, P] (the states the negatives refer to, e.g. a trace's states,
    latent values included); negatives, state_index: from Grounder.collate_negatives ([B, M] each).
    num_negatives overrides the normaliser (dataset total, or expected count for a mini-batch).
    Returns 0 when there are no negatives."""
    negatives = negatives.to(pre.device)
    mask = negatives.step_mask
    n = num_negatives if num_negatives is not None else int(mask.sum())
    if not n or not bool(mask.any()):
        return pre.sum() * 0
    s = states.gather(1, state_index.to(pre.device)[:, :, None].expand(-1, -1, states.shape[-1]))
    p_app = applicability_probability(pre, s)
    return torch.where(mask, p_app.pow(2), p_app.new_zeros(())).sum() / n


class ROSAMELoss(nn.Module):
    """The ROSAME objective as a module holding its hyperparameters.

        loss_fn = ROSAMELoss()                                              # defaults
        loss = loss_fn(pre, add, dele, s1, s2, batch)                       # transitions
        loss = loss + loss_fn.negatives(pre_n, states, neg_batch, state_index)   # negative examples
        ROSAMELoss(conditional_prior=False, del_prior_weight=0)             # ROSAME 0.3.0's objective
    """

    def __init__(self, prior_weight: float = 0.2, endpoint_weight: float = 1.0, reduction: str = "transition",
                 del_prior_weight: float = 0.2, conditional_prior: bool = True, negative_weight: float = 1.0,
                 del_prior: str = "no_delete"):
        super().__init__()
        if prior_weight < 0 or del_prior_weight < 0 or negative_weight < 0:
            raise ValueError("prior_weight, del_prior_weight and negative_weight must be >= 0")
        if endpoint_weight <= 0:
            raise ValueError("endpoint_weight must be > 0")
        if reduction not in REDUCTIONS:
            raise ValueError(f"reduction must be one of {REDUCTIONS}, got {reduction!r}")
        if del_prior not in DEL_PRIORS:
            raise ValueError(f"del_prior must be one of {DEL_PRIORS}, got {del_prior!r}")
        self.del_prior = del_prior
        self.prior_weight, self.endpoint_weight, self.reduction = prior_weight, endpoint_weight, reduction
        self.del_prior_weight, self.conditional_prior, self.negative_weight = del_prior_weight, conditional_prior, negative_weight

    def forward(self, pre, add, dele, s1, s2, batch: GroundedBatch, num_transitions: Optional[float] = None,
                return_terms: bool = False):
        return rosame_loss(pre, add, dele, s1, s2, batch, prior_weight=self.prior_weight,
                           del_prior_weight=self.del_prior_weight, del_prior=self.del_prior,
                           conditional_prior=self.conditional_prior,
                           endpoint_weight=self.endpoint_weight, reduction=self.reduction,
                           num_transitions=num_transitions, return_terms=return_terms)

    def negatives(self, pre, states, negatives: GroundedBatch, state_index, num_negatives: Optional[float] = None):
        """negative_weight * the average of P(applicable)^2 over the negative examples."""
        return self.negative_weight * negative_loss(pre, states, negatives, state_index, num_negatives=num_negatives)

    def extra_repr(self) -> str:
        return (f"prior_weight={self.prior_weight}, del_prior_weight={self.del_prior_weight}, "
                f"del_prior={self.del_prior!r}, "
                f"conditional_prior={self.conditional_prior}, negative_weight={self.negative_weight}, "
                f"endpoint_weight={self.endpoint_weight}, reduction={self.reduction!r}")
