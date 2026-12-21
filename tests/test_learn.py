import random
import warnings

import pytest
import torch
from helpers import (BLOCKS_MODEL, SWITCHES_MODEL, blocks_domain, blocks_traces, inapplicable_actions,
                     reference_action_model, same_model, soundness_violations, switches_domain, switches_traces)

import rosame
from planning_structs import PartialState, Trace
from rosame import DEFAULT_ASSUMPTIONS, Grounder, ROSAMELoss, learn

pytestmark = pytest.mark.slow
FAST = dict(epochs=800, min_epochs=100, patience=100)
# ROSAME 0.3.0's settings: four cases (no delete without precondition) and its prior on every occurrence.
CLASSIC = dict(assumptions=DEFAULT_ASSUMPTIONS + ("del -> pre",), loss=ROSAMELoss(conditional_prior=False, del_prior_weight=0))


def test_learns_from_traces_with_different_object_sets_and_lengths():
    d = switches_domain()                   # includes prevail conditions, which need the prior
    result = learn(d, switches_traces(random.Random(0), 60), assumptions=CLASSIC["assumptions"],
                   loss=CLASSIC["loss"], **FAST)
    assert same_model(result.action_model, reference_action_model(d)), result.action_model.diff(reference_action_model(d))
    assert result.stats["used_transitions"] == result.stats["transitions"] and result.stats["stopped_early"]
    first, last = result.history[0], result.history[-1]
    assert last["prediction"] < first["prediction"] / 10 and last["applicability"] < first["applicability"] / 5


def test_learns_from_noisy_probabilistic_states():
    d = switches_domain()
    g = Grounder(d)
    rng = torch.Generator().manual_seed(0)
    noisy = []
    for tr in switches_traces(random.Random(1), 60):
        clean = torch.stack([g.encode_state(tr.objects, s) for s in tr.states])
        noise = torch.rand(clean.shape, generator=rng) * 0.2          # true atoms in [0.8, 1], false in [0, 0.2]
        noisy.append(Trace(tr.objects, (clean - noise).abs(), tr.actions))
    result = learn(d, noisy, **CLASSIC, **FAST)
    assert same_model(result.action_model, reference_action_model(d)), result.action_model.diff(reference_action_model(d))


def test_default_settings_recover_the_reference_on_switches():
    """Five cases, the conditional precondition prior and the default "no_delete" prior: no delete that
    the data does not show (switches' reference has none without a precondition), so the reference is
    recovered exactly."""
    d = switches_domain()
    traces = switches_traces(random.Random(0), 60)
    result = learn(d, traces, **FAST)
    assert same_model(result.action_model, reference_action_model(d)), result.action_model.diff(reference_action_model(d))


def test_delete_prior_learns_a_conservative_sound_model():
    """The "delete" prior: the reference's literals all learned, plus only literals the data confirms
    everywhere (switches: move deletes the reverse connection, false before and after)."""
    d = switches_domain()
    traces = switches_traces(random.Random(0), 60)
    result = learn(d, traces, loss=ROSAMELoss(del_prior="delete"), **FAST)
    assert soundness_violations(result.action_model, traces) == []
    assert result.action_model.diff(reference_action_model(d)) == ["move: delete effect (connected ?x2 ?x1) only in this model"]


def test_negatives_determine_preconditions_without_a_prior():
    """Without a prior, transitions leave prevail conditions undetermined (an add effect explains them as
    well); negative examples pin them down."""
    d = switches_domain()
    rng = random.Random(4)
    traces = switches_traces(rng, 40)
    no_prior = ROSAMELoss(prior_weight=0, del_prior_weight=0)
    positives = learn(d, traces, loss=no_prior, **FAST)
    assert not same_model(positives.action_model, reference_action_model(d))
    with_negatives = [Trace(t.objects, t.states, t.actions,
                            negatives=[inapplicable_actions(d, SWITCHES_MODEL, t.objects, s, rng, 3) for s in t.states])
                      for t in traces]
    result = learn(d, with_negatives, loss=no_prior, **FAST)
    assert result.stats["negatives"] > 0 and "negative" in result.history[-1]
    assert same_model(result.action_model, reference_action_model(d)), result.action_model.diff(reference_action_model(d))


def test_learns_from_negatives_alone():
    d = switches_domain()
    rng = random.Random(6)
    objs = [("r0", "room"), ("r1", "room"), ("s0", "switch")]
    state = [("connected", ("r0", "r1")), ("in", ("s0", "r1")), ("off", ("s0",))]       # no power, robot nowhere
    negatives = [Trace(objs, [state], [], negatives=[inapplicable_actions(d, SWITCHES_MODEL, objs, state, rng, 6)])]
    result = learn(d, negatives, epochs=200, min_epochs=200, patience=200, unobserved_schemas="init")
    assert result.stats["used_transitions"] == 0 and result.history[-1]["negative"] < result.history[0]["negative"]
    # by default, schemas without transitions require every literal, which every negative satisfies
    fixed = learn(d, negatives, epochs=5, min_epochs=5, patience=5)
    assert fixed.stats["fixed_schemas"] == sorted(a.name for a in d.action_schemas)
    assert fixed.history[-1]["negative"] < 1e-6


def test_schemas_without_transitions_are_never_applicable_by_default():
    """A schema the transitions never show is fixed to "pre+del" (every literal a precondition that it
    deletes, no add effects: the conservative choice), and released once transitions for it arrive;
    "init" keeps 0.3.0's behaviour."""
    d = switches_domain()
    traces = [t for t in switches_traces(random.Random(0), 60)]
    without_off = [Trace(t.objects, t.states[:1], []) if any(a == "turn-off" for a, _ in t.actions) else t
                   for t in traces]
    with pytest.warns(UserWarning, match="learned conservatively"):
        result = learn(d, without_off, **FAST)
    assert result.stats["fixed_schemas"] == ["turn-off"] and result.model.fixed_schemas == {"turn-off": "pre+del"}
    am = result.action_model
    pre, add, dele = am.schema("turn-off")
    slots = [(p, x) for a, p, x in result.model.triples if a.name == "turn-off"]
    assert sorted(map(str, pre)) == sorted(map(str, slots)) == sorted(map(str, dele)) and not add
    reference = reference_action_model(d)
    assert all(line.startswith("turn-off") for line in am.diff(reference))       # the other schemas as before
    again = learn(d, traces, model=result.model, **FAST)          # data for turn-off arrives
    assert again.stats["fixed_schemas"] == [] and same_model(again.action_model, reference)
    with pytest.warns(UserWarning, match="initialisation"):
        free = learn(d, without_off, unobserved_schemas="init", **FAST)
    assert free.stats["fixed_schemas"] == [] and free.model.fixed_schemas == {}



def test_literals_fixed_by_the_user_are_kept_by_learn():
    """learn() trains the other literals of a schema with a fixed literal, never releases a literal the
    user fixed, and fixes only the unfixed literals of a schema without transitions."""
    d = switches_domain()
    traces = [t for t in switches_traces(random.Random(0), 60)]
    reference = reference_action_model(d)
    torch.manual_seed(0)
    model = rosame.ROSAME(d)
    model.fix_literals([("move", "(connected ?x2 ?x1)")], case="pre")       # not in the reference
    result = learn(d, traces, model=model, **FAST)
    assert result.stats["fixed_schemas"] == [] and model.fixed_literals == {("move", "(connected ?x2 ?x1)"): "pre"}
    assert result.action_model.diff(reference) == ["move: precondition (connected ?x2 ?x1) only in this model"]

    without_off = [Trace(t.objects, t.states[:1], []) if any(a == "turn-off" for a, _ in t.actions) else t
                   for t in traces]
    torch.manual_seed(0)
    model = rosame.ROSAME(d)
    mine = {("turn-off", "(off ?x1)"): "add", ("turn-off", "(powered)"): "pre"}
    model.fix_literals(mine)
    with pytest.warns(UserWarning, match="learned conservatively"):
        result = learn(d, without_off, model=model, **FAST)
    assert result.stats["fixed_schemas"] == ["turn-off"] and model.fixed_schemas == {}
    assert model.fixed_literals == {**{("turn-off", lit): "pre+del" for lit in model.schema_literals("turn-off")}, **mine}
    pre, add, dele = ([(p.name, x) for p, x in part] for part in result.action_model.schema("turn-off"))
    assert add == [("off", (1,))] and ("off", (1,)) not in pre + dele
    assert ("powered", ()) in pre and ("powered", ()) not in dele
    assert sorted(pre) == sorted(dele + [("powered", ())])                  # the rest: pre+del
    again = learn(d, traces, model=model, **FAST)            # data for turn-off arrives
    assert again.stats["fixed_schemas"] == [] and model.fixed_literals == mine
    assert same_model(again.action_model, reference), again.action_model.diff(reference)

@pytest.mark.parametrize("settings", ["classic", "default"])
def test_hidden_state_values_are_learned_with_the_model(settings):
    """30% of the intermediate states' entries unknown: the model is still learned (exactly, or soundly),
    the hidden values are recovered, and the observed values are returned unchanged."""
    d = switches_domain()
    g = Grounder(d)
    traces = switches_traces(random.Random(5), 60)
    hidden, truth, masks = [], [], []
    for k, tr in enumerate(traces):
        S = torch.stack([g.encode_state(tr.objects, s) for s in tr.states])
        m = torch.rand(S.shape, generator=torch.Generator().manual_seed(k)) < 0.3
        m[0] = m[-1] = False
        H = S.clone()
        H[m] = float("nan")
        hidden.append(Trace(tr.objects, H, tr.actions))
        truth.append(S)
        masks.append(m)
    result = learn(d, hidden, **(CLASSIC if settings == "classic" else {}), **FAST)
    assert result.stats["unknown_values"] == sum(int(m.sum()) for m in masks)
    if settings == "classic":
        assert same_model(result.action_model, reference_action_model(d)), result.action_model.diff(reference_action_model(d))
    else:
        assert soundness_violations(result.action_model, traces) == []
    right = sum(int(((r[m] > 0.5).float() == s[m]).sum()) for r, s, m in zip(result.states, truth, masks))
    assert right / result.stats["unknown_values"] > 0.98
    assert all(torch.equal(r[~m], s[~m]) for r, s, m in zip(result.states, truth, masks))


@pytest.mark.parametrize("seed, negatives", [(0, 0), (2, 0), (4, 3)])
def test_blocksworld_with_only_first_and_last_states_known(seed, negatives):
    """Every intermediate state unknown. With 0.4.0's first rate for unknown values (0.005), early stopping
    ended these runs before the unknown values settled, leaving a spurious add effect (ontable ?x2)."""
    d = blocks_domain()
    full, hidden = blocks_traces(random.Random(seed), 60, negatives)
    reference = reference_action_model(d, BLOCKS_MODEL)
    classic = learn(d, hidden, seed=seed, **CLASSIC)
    assert same_model(classic.action_model, reference), classic.action_model.diff(reference)
    result = learn(d, hidden, seed=seed)
    assert soundness_violations(result.action_model, full, BLOCKS_MODEL) == []
    assert not [x for x in result.action_model.diff(reference) if "only in the other model" in x]


def test_partial_states_and_unknown_actions_in_one_trace():
    d = switches_domain()
    traces = switches_traces(random.Random(7), 40)
    first = traces[0]
    partial = [PartialState({f"({p}{''.join(' ' + o for o in args)})": 1.0 for p, args in s if p != "on"})
               for s in first.states[1:-1]]
    traces[0] = Trace(first.objects, [first.states[0], *partial, first.states[-1]], first.actions)
    traces[1] = Trace(traces[1].objects, [traces[1].states[0], *[None] * (len(traces[1].actions) - 1),
                                          traces[1].states[-1]], traces[1].actions)
    result = learn(d, traces, **CLASSIC, **FAST)
    assert result.stats["traces_with_unknown_values"] == 2 and len(result.states) == 40
    assert same_model(result.action_model, reference_action_model(d)), result.action_model.diff(reference_action_model(d))


def test_trace_reduction_also_learns():
    d = switches_domain()
    result = learn(d, switches_traces(random.Random(2), 60), assumptions=CLASSIC["assumptions"],
                   loss=ROSAMELoss(reduction="trace", conditional_prior=False, del_prior_weight=0), **FAST)
    assert same_model(result.action_model, reference_action_model(d)), result.action_model.diff(reference_action_model(d))


def test_stats_and_warnings_for_unusable_data():
    d = switches_domain()
    objs = [("r0", "room"), ("r1", "room")]
    traces = [Trace(objs, [["(robot-at r0)", "(connected r0 r1)"], ["(robot-at r1)", "(connected r0 r1)"],
                           ["(robot-at r1)", "(connected r0 r1)"]], ["(move r0 r1)", "(move r1 r1)"])]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = learn(d, traces, epochs=5, min_epochs=1, patience=1)
    text = " ".join(str(x.message) for x in w)
    assert "repeats an object" in text and "turn-on" in text
    assert result.stats["ignored_repeated_objects"] == 1 and result.stats["transitions_per_schema"]["move"] == 1
    with pytest.raises(ValueError):
        learn(d, [Trace(objs, [["(robot-at r0)"]], ["(move r0 r1)"])])            # T + 1 states needed


def test_learn_from_jsonl_file(tmp_path):
    d = switches_domain()
    rosame.io.write_traces_jsonl(switches_traces(random.Random(3), 10), tmp_path / "t.jsonl")
    result = learn(d, rosame.io.read_traces_jsonl(tmp_path / "t.jsonl"), epochs=50, min_epochs=10, patience=10)
    assert "(:action turn-on" in result.to_pddl()
