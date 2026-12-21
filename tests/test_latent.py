"""Partially observed states: encoding, latent values, and priors that never push the states."""
import math
import random

import pytest
import torch
from helpers import switches_domain, switches_problem, random_actions

from planning_structs import PartialState
from rosame import Grounder, LatentStates, ROSAME, rosame_loss


def test_encode_partial_states():
    d = switches_domain()
    g = Grounder(d)
    objs = [("r0", "room"), ("r1", "room"), ("s0", "switch")]
    P = g.propositions(objs).num_props
    s = g.encode_state(objs, PartialState({"(robot-at r0)": 1, "(on s0)": 0, "(off s0)": 0.7}))
    known = ~torch.isnan(s)
    assert int(known.sum()) == 3 and sorted(s[known].tolist()) == pytest.approx([0, 0.7, 1])
    assert torch.isnan(g.encode_state(objs, None)).all() and g.encode_state(objs, None).shape == (P,)
    closed = g.encode_state(objs, ["(robot-at r0)"])
    assert not torch.isnan(closed).any() and closed.sum() == 1                     # lists stay closed-world
    assert g.decode_state(objs, s) == [("robot-at", ("r0",)), ("off", ("s0",))]


def test_latent_values_only_where_unknown():
    values = torch.tensor([[[1.0, float("nan"), 0.3], [float("nan"), 0.0, float("nan")]]])
    latent = LatentStates(values)
    S = latent()
    assert latent.num_unknown == 3
    assert S[0, 0, 0] == 1 and float(S[0, 0, 2]) == pytest.approx(0.3) and S[0, 1, 1] == 0
    assert 0.4 < float(S[0, 0, 1]) < 0.6
    (S * torch.arange(6.0).view(1, 2, 3)).sum().backward()
    g = latent.logits.grad
    assert g[0, 0, 0] == 0 and g[0, 0, 2] == 0 and g[0, 1, 1] == 0 and g[0, 0, 1] != 0 and g[0, 1, 2] != 0
    opt = torch.optim.Adam(latent.parameters(), lr=0.1)
    for _ in range(20):
        opt.zero_grad()
        latent().sum().backward()
        opt.step()
    after = latent()
    assert after[0, 0, 0] == 1 and float(after[0, 0, 2]) == pytest.approx(0.3) and after[0, 1, 1] == 0    # known values fixed
    assert after[0, 0, 1] < 0.4
    latent.reset(opt)
    assert latent.logits not in opt.state and 0.4 < float(latent()[0, 0, 1]) < 0.6


@pytest.mark.parametrize("del_prior", ["delete", "no_delete"])
def test_priors_never_push_the_states(del_prior):
    """The priors' weights are evaluated without gradient: the prior terms send no gradient to the
    states (latent values or a perception network), only to the model."""
    d = switches_domain()
    g = Grounder(d)
    torch.manual_seed(0)
    model = ROSAME(d)
    rng = random.Random(0)
    objs = [switches_problem(rng)[0] for _ in range(2)]
    gb = g.collate(objs, [random_actions(d, o, rng, 3) for o in objs])
    S = torch.rand(2, 4, gb.num_props_max, requires_grad=True)
    pre, add, dele = model(gb)
    terms = rosame_loss(pre, add, dele, S[:, :-1], S[:, 1:], gb, del_prior=del_prior, return_terms=True)
    for name in ("prior", "del_prior"):
        assert terms[name].item() > 0
        gs, = torch.autograd.grad(terms[name], S, retain_graph=True, allow_unused=True)
        assert gs is None or gs.abs().sum() == 0
        gp = torch.autograd.grad(terms[name], list(model.parameters()), retain_graph=True, allow_unused=True)
        assert any(x is not None and x.abs().sum() > 0 for x in gp)


def test_conditional_priors_follow_the_states():
    d = switches_domain()
    g = Grounder(d)
    torch.manual_seed(0)
    model = ROSAME(d)
    objs = [("r0", "room"), ("r1", "room"), ("s0", "switch")]
    gb = g.collate([objs], [["(move r0 r1)"]])
    pre, add, dele = model(gb)
    true, false = torch.ones(1, 2, gb.num_props_max), torch.zeros(1, 2, gb.num_props_max)
    t = lambda S, **kw: rosame_loss(pre, add, dele, S[:, :-1], S[:, 1:], gb, return_terms=True, **kw)
    assert t(true)["prior"] > 0 and t(true)["del_prior"] == 0          # true before (and after): precondition bias only
    assert t(false)["prior"] == 0 and t(false)["del_prior"] > 0        # false before and after: delete bias only
    assert t(false, conditional_prior=False)["prior"] > 0              # 0.3.0's prior applies everywhere


def test_delete_prior_directions():
    """Facts false before and after: "delete" pulls del' up, "no_delete" pulls it down, with the
    mirrored shape (strongest where the model is furthest from the preferred choice)."""
    d = switches_domain()
    g = Grounder(d)
    torch.manual_seed(0)
    model = ROSAME(d)
    objs = [("r0", "room"), ("r1", "room"), ("s0", "switch")]
    gb = g.collate([objs], [["(move r0 r1)"]])
    pre, add, dele = model(gb)
    false = torch.zeros(1, 2, gb.num_props_max)
    touched = gb.touched()[0, 0]
    for direction, sign in (("delete", -1), ("no_delete", 1)):
        x = dele.detach().clone().requires_grad_()
        t = rosame_loss(pre.detach(), add.detach(), x, false[:, :-1], false[:, 1:], gb, del_prior=direction,
                        return_terms=True)
        expected = 0.2 * ((1 - x) if direction == "delete" else x).pow(2)[0, 0][touched].sum() / 1
        assert t["del_prior"].item() == pytest.approx(expected.item(), rel=1e-6)
        grad, = torch.autograd.grad(t["del_prior"], x)
        assert (torch.sign(grad[0, 0][touched]) == sign).all()
    with pytest.raises(ValueError):
        rosame_loss(pre, add, dele, false[:, :-1], false[:, 1:], gb, del_prior="none")
    # false before, true after (an addition): only the "no_delete" prior applies there (weight 1 - s1)
    added = torch.cat([false[:, :1], torch.ones_like(false[:, 1:])], 1)
    t = lambda direction: rosame_loss(pre, add, dele, added[:, :-1], added[:, 1:], gb, del_prior=direction,
                                      return_terms=True)["del_prior"].item()
    assert t("delete") == 0 and t("no_delete") > 0
