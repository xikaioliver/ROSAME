"""Test-only helpers: two small domains defined in code, a reference STRIPS simulator on sets of
atoms, and naive reference implementations to check the package against.

- fixture_domain(): abstract names, typing with inheritance (B is an A), arities 0 to 3.
- switches_domain(): a robot moves around a one-way ring of rooms and turns switches on and off when
  the power is on; it has prevail conditions (connected, robot-at, in, powered), add effects, and
  delete effects.
"""
from __future__ import annotations

import random
from itertools import permutations
from typing import List, Tuple

import torch

from planning_structs import ActionModel, Domain, Trace


def fixture_domain() -> Domain:
    return Domain([("A", None), ("B", "A"), ("C", None)],
                  [("p0", []), ("p1", ["A"]), ("p2", ["A", "C"]), ("p3", ["B", "B", "C"])],
                  [("x", ["B", "C"]), ("y", ["A", "A"]), ("z", ["B", "B", "C"])], name="fixture")


def fixture_objects(rng: random.Random) -> List[Tuple[str, str]]:
    return ([(f"a{i}", "A") for i in range(rng.randint(1, 2))] + [(f"b{i}", "B") for i in range(rng.randint(2, 3))]
            + [(f"c{i}", "C") for i in range(rng.randint(1, 2))])


SWITCHES_PDDL = """
(define (domain switches)
  (:requirements :strips :typing)
  (:types switch - device room device)
  (:predicates (powered) (robot-at ?r - room) (in ?d - device ?r - room) (connected ?a ?b - room)
               (on ?s - switch) (off ?s - switch))
  (:action move :parameters (?from ?to - room)
    :precondition (and (robot-at ?from) (connected ?from ?to))
    :effect (and (robot-at ?to) (not (robot-at ?from))))
  (:action turn-on :parameters (?s - switch ?r - room)
    :precondition (and (powered) (robot-at ?r) (in ?s ?r) (off ?s))
    :effect (and (on ?s) (not (off ?s))))
  (:action turn-off :parameters (?s - switch ?r - room)
    :precondition (and (powered) (robot-at ?r) (in ?s ?r) (on ?s))
    :effect (and (off ?s) (not (on ?s)))))
"""

SWITCHES_MODEL = {   # schema -> (pre, add, del), literals as (predicate, parameter positions)
    "move": ([("robot-at", (1,)), ("connected", (1, 2))], [("robot-at", (2,))], [("robot-at", (1,))]),
    "turn-on": ([("powered", ()), ("robot-at", (2,)), ("in", (1, 2)), ("off", (1,))], [("on", (1,))], [("off", (1,))]),
    "turn-off": ([("powered", ()), ("robot-at", (2,)), ("in", (1, 2)), ("on", (1,))], [("off", (1,))], [("on", (1,))]),
}


def switches_domain() -> Domain:
    return Domain([("switch", "device"), ("room", None), ("device", None)],
                  [("powered", []), ("robot-at", ["room"]), ("in", ["device", "room"]), ("connected", ["room", "room"]),
                   ("on", ["switch"]), ("off", ["switch"])],
                  [("move", ["room", "room"]), ("turn-on", ["switch", "room"]), ("turn-off", ["switch", "room"])],
                  name="switches")


def reference_action_model(domain: Domain, spec=SWITCHES_MODEL) -> ActionModel:
    am = ActionModel(domain)
    for a, (pre, add, dele) in spec.items():
        for book, lits in ((am.preconditions, pre), (am.add_effects, add), (am.del_effects, dele)):
            book[a] = [(domain.get_predicate(p), x) for p, x in lits]
    return am


def simulate(domain: Domain, spec, objects, init, steps: int, rng: random.Random):
    """Random walk under a STRIPS model, on Python sets of atoms (independent of the package)."""
    states, actions, s = [set(init)], [], set(init)
    names = [n for n, _ in objects]
    types = {n: domain.get_type(t) for n, t in objects}
    for _ in range(steps):
        options = []
        for a in domain.action_schemas:
            for args in permutations(names, a.arity):
                if not all(types[o].is_child_of(t) for o, t in zip(args, a.types)):
                    continue
                pre, add, dele = spec[a.name]
                g = lambda lits: {(p, tuple(args[i - 1] for i in x)) for p, x in lits}
                if g(pre) <= s:
                    options.append((a.name, args, g(add), g(dele)))
        name, args, add, dele = rng.choice(options)
        s = (s - dele) | add
        states.append(set(s))
        actions.append((name, args))
    return states, actions


def switches_problem(rng: random.Random):
    """Objects and initial state: 3-4 rooms in a one-way ring, 1-3 switches, power on 60% of the time."""
    rooms = [f"r{i}" for i in range(rng.randint(3, 4))]
    switches = [f"s{i}" for i in range(rng.randint(1, 3))]
    objects = [(r, "room") for r in rooms] + [(s, "switch") for s in switches]
    init = {("robot-at", (rng.choice(rooms),))}
    init |= {("connected", (rooms[i], rooms[(i + 1) % len(rooms)])) for i in range(len(rooms))}
    init |= {("in", (s, rng.choice(rooms))) for s in switches}
    init |= {(rng.choice(["on", "off"]), (s,)) for s in switches}
    if rng.random() < 0.6:
        init.add(("powered", ()))
    return objects, init


def switches_traces(rng: random.Random, n: int, lengths=(3, 8)):
    d = switches_domain()
    out = []
    for _ in range(n):
        objects, init = switches_problem(rng)
        states, actions = simulate(d, SWITCHES_MODEL, objects, init, rng.randint(*lengths), rng)
        out.append(Trace(objects, states, actions))
    return out


def inapplicable_actions(domain: Domain, spec, objects, state, rng: random.Random, n: int):
    """Up to n actions (distinct objects, well typed) whose preconditions under `spec` fail in `state`."""
    names = [n_ for n_, _ in objects]
    types = {o: domain.get_type(t) for o, t in objects}
    options = []
    for a in domain.action_schemas:
        for args in permutations(names, a.arity):
            if all(types[o].is_child_of(t) for o, t in zip(args, a.types)) and \
                    not {(p, tuple(args[i - 1] for i in x)) for p, x in spec[a.name][0]} <= set(state):
                options.append(f"({a.name}{''.join(' ' + o for o in args)})")
    return rng.sample(options, min(n, len(options)))


def soundness_violations(model_am, traces, spec=SWITCHES_MODEL):
    """Checks a learned model against the reference: preconditions and deletes may only add literals that
    every transition of the data confirms (true before; false before and after), add effects must match."""
    out = []
    for a, (pre, add, dele) in spec.items():
        lp, la, ld = (set((p.name, tuple(x)) for p, x in lits) for lits in model_am.schema(a))
        if not set(pre) <= lp: out.append(f"{a}: missing precondition(s) {set(pre) - lp}")
        if set(add) != la: out.append(f"{a}: add effects {la} != {set(add)}")
        if not set(dele) <= ld: out.append(f"{a}: missing delete(s) {set(dele) - ld}")
        for tr in traces:
            for t, (name, args) in enumerate(tr.actions):
                if name != a:
                    continue
                g = lambda lit: (lit[0], tuple(args[i - 1] for i in lit[1]))
                s1, s2 = tr.states[t], tr.states[t + 1]
                out += [f"{a}: extra precondition {l} false before {name}{args}" for l in lp - set(pre) if g(l) not in s1]
                out += [f"{a}: extra delete {l} true around {name}{args}" for l in ld - set(dele) if g(l) in s1 or g(l) in s2]
    return sorted(set(out))


BLOCKS_MODEL = {
    "pickup": ([("clear", (1,)), ("ontable", (1,)), ("handempty", ())], [("holding", (1,))],
               [("clear", (1,)), ("ontable", (1,)), ("handempty", ())]),
    "putdown": ([("holding", (1,))], [("clear", (1,)), ("ontable", (1,)), ("handempty", ())], [("holding", (1,))]),
    "stack": ([("holding", (1,)), ("clear", (2,))], [("on", (1, 2)), ("clear", (1,)), ("handempty", ())],
              [("holding", (1,)), ("clear", (2,))]),
    "unstack": ([("on", (1, 2)), ("clear", (1,)), ("handempty", ())], [("holding", (1,)), ("clear", (2,))],
                [("on", (1, 2)), ("clear", (1,)), ("handempty", ())]),
}


def blocks_domain() -> Domain:
    return Domain([("block", None)],
                  [("on", ["block", "block"]), ("ontable", ["block"]), ("clear", ["block"]), ("holding", ["block"]),
                   ("handempty", [])],
                  [("pickup", ["block"]), ("putdown", ["block"]), ("stack", ["block", "block"]),
                   ("unstack", ["block", "block"])], name="blocksworld")


def blocks_traces(rng: random.Random, n: int, negatives: int = 0):
    """Random walks of 3-6 steps over 3-5 blocks, half starting with a block held. Returns the full traces
    and the same traces with only the first and last states known (intermediate states None), each state
    with `negatives` inapplicable actions."""
    d = blocks_domain()
    full, hidden = [], []
    for _ in range(n):
        names = [f"b{i}" for i in range(rng.randint(3, 5))]
        blocks = names[:]
        rng.shuffle(blocks)
        init = set()
        if rng.random() < 0.5:
            init.add(("holding", (blocks.pop(),)))
        else:
            init.add(("handempty", ()))
        towers = []
        for b in blocks:
            if towers and rng.random() < 0.5:
                towers[rng.randrange(len(towers))].append(b)
            else:
                towers.append([b])
        for t in towers:
            init |= {("ontable", (t[0],)), ("clear", (t[-1],))} | {("on", (t[i + 1], t[i])) for i in range(len(t) - 1)}
        objects = [(b, "block") for b in names]
        states, actions = simulate(d, BLOCKS_MODEL, objects, init, rng.randint(3, 6), rng)
        negs = [inapplicable_actions(d, BLOCKS_MODEL, objects, s, rng, negatives) for s in states] if negatives else None
        full.append(Trace(objects, states, actions))
        hidden.append(Trace(objects, [states[0]] + [None] * (len(actions) - 1) + [states[-1]], actions, negatives=negs))
    return full, hidden


def random_actions(domain: Domain, objects, rng: random.Random, n: int):
    """n random grounded actions (distinct, type-compatible objects), as (name, args)."""
    from planning_structs import Instance
    acts = Instance(domain, objects).actions
    return [(a.action_schema.name, tuple(o.name for o in a.args)) for a in (rng.choice(acts) for _ in range(n))]


def naive_propositions(domain: Domain, objects) -> List[Tuple[str, Tuple[str, ...]]]:
    """Proposition order by definition: permutations filtered by type."""
    types = {n: domain.get_type(t) for n, t in objects}
    names = [n for n, _ in objects]
    return [(p.name, args) for p in domain.predicates for args in permutations(names, p.arity)
            if all(types[o].is_child_of(t) for o, t in zip(args, p.types))]


def slot_values(model) -> torch.Tensor:
    """[N, 3] per lifted slot: P(pre), P(add), P(del and not add), summed case by case."""
    from rosame.cases import CASE_ROLES
    probs = model.case_probabilities()
    cols = [[CASE_ROLES[c][0] for c in model.cases], [CASE_ROLES[c][1] for c in model.cases],
            [CASE_ROLES[c][2] and not CASE_ROLES[c][1] for c in model.cases]]
    return torch.stack([sum(probs[:, i] for i, on in enumerate(col) if on) if any(col) else probs[:, 0] * 0
                        for col in cols], 1)


def naive_ground(model, domain: Domain, objects, action) -> torch.Tensor:
    """[3, P] grounded (pre, add, del) of one action call, slot by slot, from the case probabilities."""
    values = slot_values(model)
    props = {a: i for i, a in enumerate(naive_propositions(domain, objects))}
    out = torch.zeros(3, len(props))
    name, args = action
    for k, (a, p, x) in enumerate(model.triples):
        if a.name == name:
            j = props[(p.name, tuple(args[i - 1] for i in x))]
            out[:, j] += values[k]
    return out


def same_model(a: ActionModel, b: ActionModel) -> bool:
    return a == b and not a.diff(b)
