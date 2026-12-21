import pytest
import random

import torch
from helpers import fixture_domain, fixture_objects, naive_ground, random_actions, switches_domain, switches_problem

from planning_structs import Instance
from rosame import Grounder, ROSAME, rosame_loss
from rosame.cases import CASE_ROLES
from rosame.io import read_pddl_domain


def random_batch(d, rng, n=6):
    objs_list, acts_list = [], []
    for _ in range(n):
        objs = fixture_objects(rng) if d.name == "fixture" else switches_problem(rng)[0]
        objs_list.append(objs)
        acts_list.append(random_actions(d, objs, rng, rng.randint(1, 5)))
    return objs_list, acts_list


def test_batched_grounding_matches_naive_reference():
    for d in (fixture_domain(), switches_domain()):
        torch.manual_seed(0)
        model, g = ROSAME(d), Grounder(d)
        objs_list, acts_list = random_batch(d, random.Random(0))
        gb = g.collate(objs_list, acts_list)
        out = torch.stack(model(gb)).detach()                    # [3, B, T, P_max]
        for b, (objs, acts) in enumerate(zip(objs_list, acts_list)):
            P = g.propositions(objs).num_props
            for t, a in enumerate(acts):
                assert torch.allclose(out[:, b, t, :P], naive_ground(model, d, objs, a).detach(), atol=1e-7)
            assert out[:, b, :, P:].abs().sum() == 0              # padded propositions
            assert out[:, b, len(acts):].abs().sum() == 0         # padded steps


def test_single_instance_api_matches_batched():
    d = fixture_domain()
    torch.manual_seed(0)
    model, g = ROSAME(d), Grounder(d)
    objs = fixture_objects(random.Random(2))
    inst = Instance(d, objs)
    model.set_instance(inst)
    idx = list(range(0, inst.num_actions, 3))
    assert torch.equal(torch.stack(model(idx)), torch.stack(model(g.collate([objs], [idx])))[:, 0])


def test_gradients_reach_every_real_state_entry_and_no_padding():
    d = switches_domain()
    torch.manual_seed(0)
    model, g = ROSAME(d), Grounder(d)
    objs_list, acts_list = random_batch(d, random.Random(1))
    gb = g.collate(objs_list, acts_list)
    T, P = gb.schema.shape[1], gb.num_props_max
    states = torch.rand(len(objs_list), T + 1, P, requires_grad=True)
    pre, add, dele = model(gb)
    rosame_loss(pre, add, dele, states[:, :-1], states[:, 1:], gb).backward()
    for b, acts in enumerate(acts_list):
        Pb = int(gb.prop_mask[b].sum())
        assert (states.grad[b, :len(acts) + 1, :Pb] != 0).all()    # touched or not, every real entry
        assert states.grad[b, :, Pb:].abs().sum() == 0
        assert states.grad[b, len(acts) + 1:].abs().sum() == 0
    assert all(p.grad is not None for p in model.parameters())


def test_state_dict_round_trip():
    d = fixture_domain()
    torch.manual_seed(0)
    a = ROSAME(d)
    assert not any("schema_triples" in k for k in a.state_dict())   # derived buffer, not saved
    torch.manual_seed(1)
    b = ROSAME(d)
    b.load_state_dict(a.state_dict(), strict=True)
    assert torch.equal(a.lifted_effects(), b.lifted_effects())


@pytest.mark.parametrize("assumptions", [None, [], ["del -> pre"]])
def test_action_model_follows_most_likely_cases_and_round_trips_through_pddl(assumptions):
    d = fixture_domain()
    torch.manual_seed(0)
    model = ROSAME(d) if assumptions is None else ROSAME(d, assumptions=assumptions)
    am, cases = model.action_model(), model.learned_cases().tolist()
    for (a, p, x), c in zip(model.triples, cases):
        pre, add, dele = am.schema(a.name)
        want = CASE_ROLES[model.cases[c]]
        assert ((p, x) in pre, (p, x) in add, (p, x) in dele) == want
    assert read_pddl_domain(model.to_pddl()).action_model == am


def test_fixed_schemas_are_one_hot_untrained_and_survive_checkpoints():
    d = fixture_domain()
    torch.manual_seed(0)
    model = ROSAME(d)
    name = d.action_schemas[0].name
    before = model.case_probabilities().detach().clone()
    model.fix_schemas([name], case="pre")
    mine = torch.tensor([a.name == name for a, _, _ in model.triples])
    pre, add, dele = model.dw.forward_all()
    assert (pre[mine] == 1).all() and (add[mine] == 0).all() and (dele[mine] == 0).all()
    model.fix_schemas([name])                                                      # default "pre+del"
    probs = model.case_probabilities()
    assert torch.equal(probs[mine], torch.nn.functional.one_hot(torch.full((int(mine.sum()),), model.cases.index("pre+del")),
                                                                 len(model.cases)).float())
    assert torch.equal(probs[~mine], before[~mine])
    pre, add, dele = model.dw.forward_all()
    assert (pre[mine] == 1).all() and (add[mine] == 0).all() and (dele[mine] == 1).all()
    pre.sum().backward()
    grads = [p.grad for p in model.dw.pam_for(d.action_schemas[0]).parameters()]
    assert all(g is None or g.abs().sum() == 0 for g in grads)
    state = model.state_dict()
    other = ROSAME(d)
    other.load_state_dict(state)
    assert other.fixed_schemas == {name: "pre+del"}
    old = {k: v for k, v in state.items() if not k.endswith("fixed_case")}       # a 0.3.0-style checkpoint
    third = ROSAME(d)
    third.load_state_dict(old, strict=True)
    assert third.fixed_schemas == {}
    model.unfix_schemas()
    assert model.fixed_schemas == {} and torch.equal(model.case_probabilities(), before)
    with pytest.raises(ValueError):
        model.fix_schemas(["no-such-action"])
    with pytest.raises(ValueError):
        ROSAME(d, assumptions=["not del"]).fix_schemas([name])


def test_single_literals_can_be_fixed_and_released():
    d = switches_domain()
    torch.manual_seed(0)
    model = ROSAME(d)
    assert model.schema_literals("move") == ["(powered)", "(robot-at ?x1)", "(robot-at ?x2)",
                                             "(connected ?x1 ?x2)", "(connected ?x2 ?x1)"]
    before = model.case_probabilities().detach().clone()
    index = {(a.name, ROSAME.literal_str(p, x)): i for i, (a, p, x) in enumerate(model.triples)}
    model.fix_literals([("move", "(connected ?x2 ?x1)"), ("move", "robot-at", (2,))], case="add")
    model.fix_literals({("turn-off", "(on ?x1)"): "pre+del", ("turn-off", " ( powered ) "): "pre"})
    expected = {("move", "(connected ?x2 ?x1)"): "add", ("move", "(robot-at ?x2)"): "add",
                ("turn-off", "(on ?x1)"): "pre+del", ("turn-off", "(powered)"): "pre"}
    assert model.fixed_literals == expected and model.fixed_schemas == {}
    probs = model.case_probabilities()
    fixed = torch.zeros(len(model.triples), dtype=torch.bool)
    for key, case in expected.items():
        fixed[index[key]] = True
        assert probs[index[key], model.cases.index(case)] == 1 and probs[index[key]].sum() == 1
    assert torch.equal(probs[~fixed], before[~fixed])                         # the schemas' other literals
    pre, add, dele = model.dw.forward_all()
    i = index[("move", "(robot-at ?x2)")]
    assert (pre[i], add[i], dele[i]) == (0, 1, 0)
    probs[~fixed].sum().backward()                                            # the other literals still train
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in model.dw.pam_for(d.action_schemas[0]).parameters())
    # a fixed literal passes no gradient
    model.zero_grad()
    probs = model.case_probabilities()
    probs[index[("move", "(robot-at ?x2)")], 0].backward()
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in model.parameters())
    # checkpoints keep the fixes and who made them
    other = ROSAME(d)
    other.load_state_dict(model.state_dict())
    assert other.fixed_literals == expected and not other.dw.fixed_by_learn.any()
    prerelease = {k: v for k, v in model.state_dict().items() if not k.endswith("fixed_by_learn")}
    third = ROSAME(d)
    third.load_state_dict(prerelease, strict=True)                            # pre-release builds: learn() owned every fix
    assert third.fixed_literals == expected and torch.equal(third.dw.fixed_by_learn, third.dw.fixed_case >= 0)
    # a whole schema fixed to one case is listed as a fixed schema too
    model.fix_schemas("turn-on", case="pre")
    assert model.fixed_schemas == {"turn-on": "pre"}
    model.unfix_literals([("move", "(connected ?x2 ?x1)")])
    assert ("move", "(connected ?x2 ?x1)") not in model.fixed_literals
    model.unfix_schemas(["move", "turn-on"])
    assert model.fixed_literals == {k: v for k, v in expected.items() if k[0] == "turn-off"}
    model.unfix_schemas()
    assert model.fixed_literals == {} and torch.equal(model.case_probabilities(), before)
    for bad in [("move", "(connected ?x3 ?x1)"), ("move", "(powered ?x1)"), ("move", "connected ?x1 ?x2"),
                ("fly", "(powered)"), ("move", "connected", (1, 1))]:
        with pytest.raises(ValueError):
            model.fix_literals([bad])
    with pytest.raises(TypeError):
        model.fix_literals(["move"])
    with pytest.raises(ValueError):
        model.fix_literals({("move", "(powered)"): "pre+add+del"})
    assert model.fixed_literals == {}
