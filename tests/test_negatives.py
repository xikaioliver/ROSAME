"""Negative examples: P(applicable), the loss, batching and normalisation."""
import itertools
import random

import pytest
import torch
from helpers import random_actions, switches_domain, switches_problem

from planning_structs import Instance
from rosame import Grounder, ROSAME, ROSAMELoss, applicability_probability, negative_loss
from rosame.cases import CASE_ROLES
from rosame.utils import expected_count


def test_applicability_probability_matches_enumeration():
    """P(app) = prod_j (1 - pre_j (1 - s_j)) equals the probability, over every slot's case and every
    state value, that all chosen preconditions hold."""
    torch.set_default_dtype(torch.float64)
    try:
        d = switches_domain()
        torch.manual_seed(0)
        model = ROSAME(d)
        objs = [("r0", "room"), ("r1", "room"), ("s0", "switch")]
        g = Grounder(d)
        neg, _ = g.collate_negatives([objs], [[["(turn-on s0 r1)"]]])
        pre, _, _ = model(neg)
        s = torch.rand(pre.shape[-1])
        p_app = applicability_probability(pre[0, 0], s)
        probs = model.case_probabilities()
        tab = model._schema_triples
        slots = [(int(tab[neg.schema[0, 0], k]) - 1, int(neg.props[0, 0, k])) for k in range(int(neg.slot_mask[0, 0].sum()))]
        total = 0.0
        for choice in itertools.product(range(len(model.cases)), repeat=len(slots)):
            p_choice = 1.0
            needed = set()
            for (n, j), c in zip(slots, choice):
                p_choice = p_choice * probs[n, c]
                if CASE_ROLES[model.cases[c]][0]:
                    needed.add(j)
            p_true = 1.0
            for j in needed:
                p_true = p_true * s[j]
            total = total + p_choice * p_true
        assert float(p_app) == pytest.approx(float(total), rel=1e-10)
    finally:
        torch.set_default_dtype(torch.float32)


def test_collate_negatives_state_index_and_masking():
    d = switches_domain()
    g = Grounder(d)
    objs = [("r0", "room"), ("r1", "room"), ("s0", "switch")]
    neg, idx = g.collate_negatives([objs, objs, objs], [[["(move r1 r0)"], [], ["(turn-on s0 r0)", "(move r0 r0)"]],
                                                       None, [["(move r0 r1)"]]])
    assert neg.schema.shape == (3, 3) and idx.tolist()[0] == [0, 2, 2] and idx.tolist()[2][0] == 0
    assert neg.step_mask.tolist() == [[True, True, False], [False, False, False], [True, False, False]]   # repeated objects masked


def test_negative_loss_value_gradients_normalisation_and_empty():
    d = switches_domain()
    g = Grounder(d)
    torch.manual_seed(0)
    model = ROSAME(d)
    rng = random.Random(0)
    objs_list = [switches_problem(rng)[0] for _ in range(3)]
    negs = [[random_actions(d, o, rng, 2), [], random_actions(d, o, rng, 1)] for o in objs_list]
    neg, idx = g.collate_negatives(objs_list, negs)
    P = neg.num_props_max
    states = torch.rand(3, 3, P, requires_grad=True)
    pre, _, _ = model(neg)
    loss = negative_loss(pre, states, neg, idx)
    ref = sum(float(applicability_probability(pre[b, m], states[b, int(idx[b, m])])) ** 2
              for b in range(3) for m in range(neg.schema.shape[1]) if neg.step_mask[b, m]) / 9
    assert loss.item() == pytest.approx(ref, rel=1e-5)
    loss.backward()
    assert states.grad[:, 1].abs().sum() == 0 and states.grad[:, 0].abs().sum() > 0        # only states with negatives
    assert negative_loss(pre, states, neg, idx, num_negatives=18).item() == pytest.approx(loss.item() / 2, rel=1e-6)
    assert ROSAMELoss(negative_weight=3).negatives(pre, states, neg, idx).item() == pytest.approx(3 * loss.item(), rel=1e-6)
    empty, eidx = g.collate_negatives(objs_list, [None, None, None])
    pre_e, _, _ = model(empty)
    zero = negative_loss(pre_e, states, empty, eidx)
    assert zero.item() == 0 and zero.requires_grad                                         # no negatives: no term


def test_expected_count():
    assert expected_count(1000, 10, 100) == 100
    assert expected_count(30, 4, 8) == 15
    assert expected_count(5, 1, 0) == 0
