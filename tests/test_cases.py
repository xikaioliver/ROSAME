"""Assumption rules, allowed cases, and the general next-state inference."""
import itertools
import random

import pytest
import torch
import torch.nn.functional as F
from helpers import fixture_domain, switches_domain, switches_traces

import rosame
from rosame import ALL_CASES, DEFAULT_ASSUMPTIONS, ROSAME, allowed_cases
from rosame.cases import CASE_ROLES, case_matrix, compile_rule

CLASSIC = DEFAULT_ASSUMPTIONS + ("del -> pre",)
RULES = ["not (pre and add)", "not (add and del)", "del -> pre"]


def test_allowed_cases():
    assert allowed_cases() == ("none", "add", "pre", "pre+del", "del")
    assert allowed_cases(CLASSIC) == ("none", "add", "pre", "pre+del")          # ROSAME 0.3.0's order
    assert allowed_cases([]) == ALL_CASES
    assert allowed_cases(["not del", "not (pre and add)"]) == ("none", "add", "pre")
    assert allowed_cases([lambda pre, add, dele: not dele]) == ("none", "add", "pre", "pre+add")
    with pytest.raises(ValueError, match="allow no case"):
        allowed_cases(["pre", "not pre"])
    with pytest.raises(TypeError):
        allowed_cases("not (pre and add)")                                     # a list of rules, not one


def test_rule_language():
    truth = lambda rule: [c for c in ALL_CASES if compile_rule(rule)(CASE_ROLES[c])]
    assert truth("pre <-> del") == ["none", "add", "pre+del", "pre+add+del"]
    assert truth("del -> pre -> add") == truth("del -> (pre -> add)")           # -> groups to the right
    assert truth("not pre and add or del") == truth("((not pre) and add) or del")
    assert truth("true") == list(ALL_CASES) and truth("false") == []
    assert truth("dele") == truth("del")
    for bad in ("pre and", "(pre", "foo", "pre ++ add", ""):
        with pytest.raises(ValueError):
            compile_rule(bad)


def test_case_matrix_effective_delete():
    m = case_matrix(ALL_CASES)
    for c, row in zip(ALL_CASES, m.tolist()):
        pre, add, dele = CASE_ROLES[c]
        assert row == [float(pre), float(add), float(dele and not add)]


def test_classic_rules_reproduce_rosame_0_3_0_bit_for_bit():
    d = switches_domain()
    torch.manual_seed(0)
    model = ROSAME(d, assumptions=CLASSIC)
    probs = F.softmax(model.dw.logits(), dim=-1)                               # 0.3.0's formulas:
    old = F.pad(torch.stack([probs[:, 2] + probs[:, 3], probs[:, 1], probs[:, 3]]), (1, 0))
    assert torch.equal(model.lifted_effects(), old)
    state = model.state_dict()
    assert all(v.shape[0] == 4 for k, v in state.items() if k.endswith(("mlp.4.weight", "mlp.4.bias")))
    other = ROSAME(d, assumptions=CLASSIC)
    other.load_state_dict(state, strict=True)
    with pytest.raises(RuntimeError):
        ROSAME(d).load_state_dict(state)                                       # five cases: different size


@pytest.mark.parametrize("subset", [list(s) for k in range(4) for s in itertools.combinations(RULES, k)])
def test_next_state_matches_strips_enumeration_for_every_rule_set(subset):
    torch.set_default_dtype(torch.float64)
    try:
        d = switches_domain()
        g = rosame.Grounder(d)
        traces = switches_traces(random.Random(1), 3)
        names = lambda tr: [f"({a}{''.join(' ' + o for o in args)})" for a, args in tr.actions]
        gb = g.collate([t.objects for t in traces], [names(t) for t in traces])
        torch.manual_seed(len(subset))
        model = ROSAME(d, assumptions=subset)
        s = torch.rand(len(traces), gb.schema.shape[1], gb.num_props_max)
        pre, add, dele = model(gb)
        pred = s * (1 - dele) + (1 - s) * add
        probs, tab = model.case_probabilities(), model._schema_triples
        strips = lambda c, x: torch.ones_like(x) if CASE_ROLES[c][1] else (torch.zeros_like(x) if CASE_ROLES[c][2] else x)
        expect = s.clone()
        for b in range(len(traces)):
            for t in range(int(gb.step_mask[b].sum())):
                for k in range(int(gb.slot_mask[b, t].sum())):
                    n, j = int(tab[gb.schema[b, t], k]) - 1, int(gb.props[b, t, k])
                    expect[b, t, j] = sum(probs[n, i] * strips(c, s[b, t, j]) for i, c in enumerate(model.cases))
        real = gb.step_mask[:, :, None] & gb.prop_mask[:, None, :]
        assert torch.allclose(pred[real], expect[real], atol=1e-12)
    finally:
        torch.set_default_dtype(torch.float32)


def test_learn_takes_assumptions_once():
    d = fixture_domain()
    model = ROSAME(d)
    with pytest.raises(ValueError, match="fixed"):
        rosame.learn(d, [], model=model, assumptions=[])
