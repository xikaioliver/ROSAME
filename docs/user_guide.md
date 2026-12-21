# ROSAME user guide

ROSAME learns lifted STRIPS action models, the preconditions and effects of every action schema, from
traces of states and actions. States may be symbolic, probabilistic (for example a classifier's
output) or partly unknown, and actions known not to be applicable can be given as negative examples.
The model is a PyTorch module, so it can also be trained jointly with a perception network.

This guide covers ROSAME 0.4. Section 1 gets you started; sections 2 to 7 explain the data, the
learning call and the model's assumptions and priors; sections 8 and 9 are for your own training
loops; section 14 lists what changed since 0.3.0.

1. [Getting started](#1-getting-started)
2. [Concepts](#2-concepts)
3. [Defining a domain](#3-defining-a-domain)
4. [Traces](#4-traces)
5. [Learning with `rosame.learn`](#5-learning-with-rosamelearn)
6. [Cases and assumptions](#6-cases-and-assumptions)
7. [The loss and its hyperparameters](#7-the-loss-and-its-hyperparameters)
8. [Batches and your own training loop](#8-batches-and-your-own-training-loop)
9. [Joint training with a perception model](#9-joint-training-with-a-perception-model)
10. [Reading and editing the learned model](#10-reading-and-editing-the-learned-model)
11. [Assumptions and limitations](#11-assumptions-and-limitations)
12. [Performance](#12-performance)
13. [Troubleshooting](#13-troubleshooting)
14. [Upgrading from 0.3.0](#14-upgrading-from-030)

## 1. Getting started

```bash
pip install rosame
```

This also installs PyTorch, if it is missing, and `planning-structs`, which holds the planning
structures (`Domain`, `Trace`, `ActionModel`, ...). For a GPU, install the PyTorch build for your
platform first ([pytorch.org](https://pytorch.org/get-started/locally/)).

A complete example: a robot moves between rooms and turns switches on and off. The domain gives only
the signatures; one trace of five steps is enough to learn the model.

```python
import rosame
from planning_structs import Trace

pddl = rosame.io.read_pddl_domain("""
(define (domain switches)
  (:requirements :strips :typing)
  (:types switch - device room device)
  (:predicates (powered) (robot-at ?r - room) (in ?d - device ?r - room) (connected ?a ?b - room)
               (on ?s - switch) (off ?s - switch))
  (:action move     :parameters (?from ?to - room)       :precondition (and) :effect (and))
  (:action turn-on  :parameters (?s - switch ?r - room)  :precondition (and) :effect (and))
  (:action turn-off :parameters (?s - switch ?r - room)  :precondition (and) :effect (and)))
""")

static = ["(powered)", "(in s1 r2)", "(connected r1 r2)", "(connected r2 r3)", "(connected r3 r1)"]
trace = Trace(objects=[("r1", "room"), ("r2", "room"), ("r3", "room"), ("s1", "switch")],
              states=[static + ["(robot-at r1)", "(off s1)"],
                      static + ["(robot-at r2)", "(off s1)"],
                      static + ["(robot-at r2)", "(on s1)"],
                      static + ["(robot-at r2)", "(off s1)"],
                      static + ["(robot-at r3)", "(off s1)"],
                      static + ["(robot-at r1)", "(off s1)"]],
              actions=["(move r1 r2)", "(turn-on s1 r2)", "(turn-off s1 r2)",
                       "(move r2 r3)", "(move r3 r1)"])

result = rosame.learn(pddl.domain, [trace])
print(result.action_model)
result.to_pddl(pddl_domain=pddl, path="learned.pddl")     # PDDL with your parameter names
```

prints

```
move(?x1, ?x2)
  pre: (powered) (robot-at ?x1) (connected ?x1 ?x2)
  add: (robot-at ?x2)
  del: (robot-at ?x1)
turn-on(?x1, ?x2)
  pre: (powered) (robot-at ?x2) (in ?x1 ?x2) (off ?x1)
  add: (on ?x1)
  del: (off ?x1)
turn-off(?x1, ?x2)
  pre: (powered) (robot-at ?x2) (in ?x1 ?x2) (on ?x1)
  add: (off ?x1)
  del: (on ?x1)
```

`?x1`, `?x2` are the schema's first and second parameters (`?from`, `?to` for `move`). Everything is
right except `(powered)` for `move`: the robot was always powered when it moved, and ROSAME keeps a
fact that is true before every occurrence of an action as a precondition, the conservative choice
(section 7). A trace where the robot moves without power would remove it.

Real data has many traces, possibly over different objects and of different lengths (section 4).
`result.stats` reports what the data covered, for example `result.stats["transitions_per_schema"]`;
check it first when a schema looks wrong.

## 2. Concepts

**Domain.** Types (single inheritance, everything under `object`), predicates and action schemas,
each with typed parameters. ROSAME learns the preconditions and effects; it only needs the
signatures.

**Lifted literals (slots).** For every action schema `a` and predicate `p`, ROSAME considers every
way to fill `p`'s positions with distinct, type-compatible parameters of `a`. Each such *binding* is
one lifted literal, or *slot*, written as a tuple of 1-based parameter positions: in
`move(?from, ?to)`, the literal `(connected ?to ?from)` is the slot `(connected, (2, 1))`. ROSAME
prints it as `(connected ?x2 ?x1)`, where `?xi` stands for the schema's i-th parameter, and accepts
that form wherever you name a literal (section 10). `model.triples` lists all slots as
`(schema, predicate, binding)`, and `model.schema_literals("move")` lists one schema's literals as text.

**Cases.** A literal of an action schema can be a precondition, an add effect and a delete effect
in any combination; each combination is a *case*. Assumptions (section 6) decide which cases are
allowed. By default a literal is never both a precondition and an add effect, nor both an add and a
delete effect, which leaves five cases:

| case | meaning |
|---|---|
| `none` | the literal is irrelevant to the action |
| `add` | add effect |
| `pre` | precondition, unchanged by the action |
| `pre+del` | precondition and delete effect |
| `del` | delete effect without precondition |

For every slot, ROSAME learns a probability over the allowed cases; `P(pre)` is the total
probability of the cases with a precondition, and likewise for add and delete effects. Each schema
has a small neural network (PAM) that outputs these probabilities for each of its slots.

**Object sets and propositions.** A trace's objects determine its propositions: every predicate
applied to distinct, type-compatible objects. Their order is fixed: predicates in domain order,
and for each, object tuples in lexicographic order of the objects' positions in your object list.
Only the sequence of object *types* matters, not the names, so traces whose object lists have the
same types in the same order (say, three rooms followed by two switches) share the same proposition
layout. `planning_structs.Instance(domain, objects)` lists them in this order, as `.propositions`,
and the trace's possible actions as `.actions`, with your object names. (`Grounder(domain).instance(objects)`
returns a cached instance in the same order whose objects are named `o0`, `o1`, ...)

**Grounding.** Grounding the action `turn-on(s1, r2)` copies the slot probabilities of `turn-on` to
the propositions they refer to in that trace, `(in s1 r2)`, `(robot-at r2)` and so on; every other proposition
gets 0. The *values* depend only on the schema and the *positions* only on the object set, which is
what lets ROSAME process traces over different object sets in one batch.

## 3. Defining a domain

From PDDL (preconditions and effects may be empty or absent; they are not used for learning):

```python
pddl = rosame.io.read_pddl_domain("domain.pddl")       # or the PDDL text itself
domain = pddl.domain
```

`pddl` also keeps the requirements, types, constants and parameter names, so a learned model can be
written back in the same shape (section 10). If the file does contain preconditions and effects,
`pddl.action_model` holds them as a `planning_structs.ActionModel`, which is handy for comparing a learned
model with a reference.

From a JSON specification:

```json
{"name": "switches",
 "types": [{"name": "room", "parent": null}, {"name": "device", "parent": null},
           {"name": "switch", "parent": "device"}],
 "predicates": [{"name": "robot-at", "types": ["room"]}, {"name": "in", "types": ["device", "room"]},
                {"name": "on", "types": ["switch"]}],
 "action_schemas": [{"name": "move", "types": ["room", "room"]}, {"name": "turn-on", "types": ["switch", "room"]}]}
```

```python
domain = rosame.io.read_domain_json("domain.json")
```

Or in Python:

```python
from planning_structs import Domain

domain = Domain(types=[("room", None), ("device", None), ("switch", "device")],
                predicates=[("robot-at", ["room"]), ("in", ["device", "room"]), ("on", ["switch"])],
                action_schemas=[("move", ["room", "room"]), ("turn-on", ["switch", "room"])],
                name="switches")
```

## 4. Traces

```python
from planning_structs import Trace

Trace(objects, states, actions)
```

**objects**: `[(name, type), ...]`. Include every object that states or actions mention, including
domain constants (`rosame.io.read_pddl_problem(path, pddl)` appends them for you).

**states**: `T + 1` states, in one of these forms:

- a list of states, each an iterable of true atoms: `["(robot-at r1)", "(in s1 r2)"]`;
  all other atoms are false;
- a list of states, each a dictionary of probabilities: `{"(robot-at r1)": 0.93, "(on s1)": 0.81}`;
  atoms not listed have probability 0;
- vectors of probabilities, as a tensor or array `[T + 1, P]` or a list of vectors, in the package's
  proposition order (section 2) or in the trace's own order (below).

**Partially observed states.** ROSAME distinguishes a value known with some probability from a value
that is not known at all. Known true is probability 1, known false is 0, and an uncertain value is a
probability in between; an *unknown* value has no probability. Write unknown values as:

- `planning_structs.PartialState({"(robot-at r1)": 1, "(on s1)": 0.2})`: the listed atoms have
  these probabilities, every other atom is unknown;
- `None` for a state of which nothing is known;
- `NaN` entries in vector states.

A list or dictionary state stays closed-world: it never contains unknown values. `learn` gives each
unknown value a learnable variable and fits it together with the model (section 5); known values
never change. Since unknown values are tied together along a trace, `learn` always processes a trace
as a whole.

Atoms may be written `"(in s1 r2)"`, `"in s1 r2"`, `("in", "s1", "r2")` or `("in", ("s1", "r2"))`. Atoms that
have no proposition (an unknown predicate or object, a type mismatch, or a repeated object such as
`(connected r1 r1)`) are ignored with a warning; `learn(..., on_unknown_atom="raise")` makes them errors.

**actions**: `T` action calls in the same forms as atoms, such as `"(move r1 r2)"`, or
`planning_structs.Action` objects, or integers (below). `None` marks an unknown action; that
transition is skipped. Calls that repeat an object (`(move r1 r1)`) are also
skipped with a warning, because ROSAME binds distinct objects to distinct parameters (section 11).

**negatives** (optional): actions known *not* to be applicable in a state, one list per state:

```python
Trace(objects, states, actions,
      negatives=[["(move r2 r1)"], [], ["(turn-on s1 r1)", "(turn-off s1 r2)"], []])   # T + 1 lists
```

`negatives[t]` refers to `states[t]`, which may be partially observed. Negative actions take the
same forms as actions. A negative example on its own (a state and an action not applicable in it)
is a trace with just that state, an empty list of executed actions (so no transitions), and the
action in `negatives`: `Trace(objects, [state], [], negatives=[[action]])`. Several actions not
applicable in the same state go in the same list.

Atoms may also be `planning_structs.Proposition` objects. Objects inside `Action` and `Proposition`
objects are matched by name to the trace's objects.

**Data in its own order.** Vector states and integer actions normally follow the package's order:
`Instance(domain, objects).propositions` and `.actions` (section 2). Data that comes in its own order
(from a simulator, a dataset or another code base) declares it instead, and ROSAME reorders it:

```python
Trace(objects, states=vectors, actions=indices,
      proposition_order=["(robot-at r1)", "(robot-at r2)", ...],   # names of the vector entries
      action_order=["(move r1 r2)", "(move r2 r1)", ...])         # what each integer refers to
```

Duplicates in either order are errors. Propositions of the object set that `proposition_order`
does not name are errors too, unless `learn(..., missing_propositions="zero")` fills them with 0,
or `missing_propositions="unknown"` treats them as unknown values.
Atoms in the order with no proposition (e.g. repeated objects) are dropped with a warning
(`on_unknown_atom`). Generate order lists from the code that produced the data, never by hand.

Traces may have different object sets and different lengths. To store traces, use JSON lines:

```python
rosame.io.write_traces_jsonl(traces, "traces.jsonl", domain=domain)   # domain needed for tensor states
traces = rosame.io.read_traces_jsonl("traces.jsonl")
```

Each line looks like
`{"objects": [["r1", "room"], ["r2", "room"]], "states": [["(robot-at r1)"], {"(robot-at r2)": 0.9}], "actions": ["(move r1 r2)"]}`.
A partially observed state is written `{"partial": {"(robot-at r2)": 1}}` and an unknown state
`null`. Traces with negative examples store `"negatives"`, and traces with declared orders
`"proposition_order"` (with states as vectors, `null` for unknown entries) and `"action_order"`
(with integer actions).

## 5. Learning with `rosame.learn`

```python
result = rosame.learn(domain, traces)
```

| argument | default | meaning |
|---|---|---|
| `loss` | `ROSAMELoss()` | the objective and its hyperparameters (section 7) |
| `assumptions` | `None` | rules deciding the allowed cases of a new `ROSAME` (section 6); `None` means `rosame.DEFAULT_ASSUMPTIONS` |
| `epochs` | 2000 | maximum number of optimisation steps; every step uses all traces |
| `min_epochs`, `patience` | 200, 200 | stop once the most likely case of every slot has been unchanged for `patience` steps, after at least `min_epochs` |
| `lr` | 1e-3 | Adam learning rate of the model |
| `lr_states` | 0.05 | Adam learning rate of the unknown state values; much lower values let early stopping end training before the unknown values settle |
| `seed` | 0 | seed for the model initialisation; `None` leaves the random number generator alone |
| `device` | `"cpu"` | for example `"cuda"` |
| `max_elements` | 4,000,000 | memory budget per chunk, in (state × proposition) entries; larger data is processed in chunks with gradient accumulation, which leaves the full-batch gradient unchanged |
| `model` | `None` | continue training an existing `ROSAME` |
| `model_kwargs` | `None` | network sizes for a new `ROSAME` (`pam_dim`, `pam_hidden`, `pam_depth`, `pam_dropout`, `trainable_inputs`, `use_layernorm`) |
| `on_unknown_atom` | `"warn"` | `"warn"`, `"ignore"` or `"raise"` |
| `unobserved_schemas` | `"conservative"` | action schemas without any usable transition: `"conservative"` learns every literal as a precondition that the action deletes, with no add effects; `"init"` leaves them to their networks' initial values, as ROSAME 0.3.0 did |
| `missing_propositions` | `"error"` | for vector states with a `proposition_order` that misses propositions: `"error"`, `"zero"` or `"unknown"` |
| `verbose`, `log_every` | `False`, 100 | print and record the loss terms every `log_every` steps |

`result` is a `LearnResult`:

- `result.model`: the trained `ROSAME`;
- `result.action_model`: the discrete model (most likely case of every slot), a `planning_structs.ActionModel`;
- `result.to_pddl(...)`: the model as PDDL (section 10);
- `result.history`: the loss and its terms over training;
- `result.stats`: data coverage: transitions used and skipped, transitions per action schema,
  schemas without any usable transition, negative examples used and ignored, unknown state values,
  proposition counts, epochs, time;
- `result.states`: when the data has unknown values, one `[T + 1, P]` tensor per trace with the
  learned values filled in (known values unchanged), in the package's proposition order; otherwise
  `None`.

Check `result.stats["schemas_without_data"]`: the data says nothing about a schema that never occurs
in usable transitions, and `learn` warns about it. By default (`unobserved_schemas="conservative"`)
every literal of such a schema becomes a precondition that the action also deletes, and it adds
nothing. The action then applies at most where every literal over its parameters holds, which in
practice is rarely or never, and wherever it applies, the real action applies too and its successor
state contains the learned one. So it cannot make a plan valid under the learned model that the real
action would not allow, but plans that need it are not found either. (The deletes also keep the
action valid for planners: a PDDL action without effects is rejected by Fast Downward when written
through unified-planning.) `result.stats["fixed_schemas"]` lists them; when transitions for such a
schema arrive in a later `learn(..., model=result.model)`, it is learned again. Literals you fixed
yourself (section 10) are left as they are: `learn` fixes only the other literals of a schema
without data and never releases yours. With `unobserved_schemas="init"`, such a schema keeps its
network's random initial cases (apart from what negative examples say), as in ROSAME 0.3.0.

An unknown value starts near 0.5 and is learned from the transitions around it. A value no
transition constrains stays near 0.5.

**Choosing settings.** The defaults suit most data. They differ from 0.3.0's (section 14), and a few
alternatives are one argument away:

| you want | settings |
|---|---|
| models close to hand-written ones (the default): extra preconditions where the data cannot rule them out, deletes only where the data shows them | `rosame.learn(domain, traces)` |
| plans of the learned model that are also valid in reality: also delete every fact that the data cannot show survives the action | `loss=rosame.ROSAMELoss(del_prior="delete")` |
| only preconditions can be deleted (classic STRIPS, four cases) | `assumptions=rosame.DEFAULT_ASSUMPTIONS + ("del -> pre",)` |
| exactly ROSAME 0.3.0 | section 6, "ROSAME 0.3.0's model" |
| a part of the model given by you, the rest learned | `model.fix_literals(...)` before `learn(..., model=model)` (section 10) |

Section 7 explains the priors behind these choices and how much evidence overrides them.

## 6. Cases and assumptions

An assumption is a rule over a literal's three roles, written as a string with `pre`, `add` and
`del`, `not`, `and`, `or`, `->`, `<->`, `true`, `false` and parentheses, or as a Python function
`f(pre, add, dele) -> bool`. A case is allowed when every rule holds for it. The assumptions are
fixed when a `ROSAME` is created and decide how many cases its networks output.

```python
rosame.DEFAULT_ASSUMPTIONS        # ("not (pre and add)", "not (add and del)")
rosame.allowed_cases()            # ('none', 'add', 'pre', 'pre+del', 'del')
rosame.allowed_cases([])          # all eight cases
model = rosame.ROSAME(domain, assumptions=rosame.DEFAULT_ASSUMPTIONS + ("del -> pre",))
result = rosame.learn(domain, traces, assumptions=["not (pre and add)"])
```

Negative preconditions are not supported. Rules hold for every literal of every schema; rules for
particular predicates or schemas are not supported yet.

**Next states for any set of cases.** Per proposition, the action makes it true when it adds it,
false when it deletes it without adding it, and leaves it unchanged otherwise, so

```
P(s2 = 1) = P(add) + s1 * P(no add and no del) = s1 * (1 - del') + (1 - s1) * add
```

with `del' = P(del and not add)`, summed over the allowed cases. This is exact for any set of
cases, including add and delete together (add wins, as in PDDL); when that case is excluded,
`del'` is just `P(del)`.

**ROSAME 0.3.0's model** had four cases: no delete without a precondition. To reproduce it, use
`assumptions=rosame.DEFAULT_ASSUMPTIONS + ("del -> pre",)` and
`loss=rosame.ROSAMELoss(conditional_prior=False, del_prior_weight=0)`, and in `learn`
`unobserved_schemas="init"` (it matters only when a schema has no usable transition); this gives
the same networks, the same training and the same results as 0.3.0, and loads 0.3.0 checkpoints.

## 7. The loss and its hyperparameters

`rosame.ROSAMELoss` (a module) and `rosame.rosame_loss` (a function) implement the objective. For a
transition `s1 --a--> s2` and the grounded `pre`, `add`, `del` of `a` (`del` is `del'` of section
6), per proposition:

```
prediction     (s1 * (1 - del) + (1 - s1) * add  -  s2)^2       the action turns s1 into s2
applicability  ((1 - s1) * pre)^2                               its preconditions hold in s1
prior          prior_weight * s1 * (1 - pre)^2                  true before: prefer a precondition
del_prior      del_prior_weight * (1 - s1) * del^2              false before: prefer no delete
               (del_prior="no_delete", the default), or
               del_prior_weight * (1 - s1) * (1 - s2) * (1 - del)^2
                                                                false before and after: prefer a delete
               (del_prior="delete")
```

and for a negative example, an action `a` not applicable in a state `s`:

```
negative       negative_weight * P(a applicable in s)^2,   P(applicable) = prod_j (1 - pre_j * (1 - s_j))
```

`s1`, `s2` and `s` are probabilities (or 0/1 values).

```python
loss_fn = rosame.ROSAMELoss(prior_weight=0.2, del_prior_weight=0.2, del_prior="no_delete",
                            conditional_prior=True, negative_weight=1.0, endpoint_weight=1.0,
                            reduction="transition")
loss = loss_fn(pre, add, dele, s1, s2, batch)
terms = loss_fn(pre, add, dele, s1, s2, batch, return_terms=True)   # loss, prediction, applicability, prior, del_prior
loss = loss + loss_fn.negatives(pre_neg, states, neg_batch, state_index)   # section 8
```

These are the defaults; `ROSAMELoss()` gives the same. Each prior resolves something the data
cannot tell, and yields to evidence.

**`prior_weight`** (λ in the paper, default 0.2). A fact true before and after every occurrence of
an action may be a precondition or irrelevant; the data cannot tell. The prior resolves this in
favour of a precondition, which is the conservative choice: an extra precondition only makes the
action applicable in fewer states. It applies where the fact is true before the action (weight
`s1`). It also sets how much noise is tolerated: a fact remains a precondition while the occurrences
where it is false before number fewer than `prior_weight` times those where it is true before, i.e.
while it is false before in fewer than `prior_weight / (1 + prior_weight)` of the action's
occurrences (about 17% for 0.2). Lower it if your data is clean and extra preconditions are a
problem; raise it for noisier data. Values above 1 are not recommended. 0 disables the prior.

**`del_prior`** (default `"no_delete"`) and **`del_prior_weight`** (default 0.2). Where a fact is
false before an action, the data cannot tell whether the action deletes it: deleting a false fact
changes nothing. With five cases a literal may be deleted without being a precondition, so something
must decide these facts; without a delete prior (`del_prior_weight=0`), nothing in the data does,
and the result depends on the initialisation.

- `"no_delete"` (the default) is the mirror of the precondition prior: the term
  `del_prior_weight * (1 - s1) * del^2` prefers no delete wherever the fact is false before. A
  delete without a precondition is learned only where the data shows the fact true before and false
  after: it wins when the occurrences where the fact is true before and deleted number more than
  `del_prior_weight` times those where it is false before (a share above
  `del_prior_weight / (1 + del_prior_weight)`, about 17% for 0.2). Since a fact is false before most
  occurrences of most actions, the same weight biases more strongly against deletes than the
  precondition prior does against irrelevant literals. Learned models stay close to hand-written
  ones. The price: an action that really deletes a fact never seen true before it does not learn
  that delete, so a learned state can contain a fact the real state lacks.
- `"delete"` prefers a delete for facts false before and after the action (weight
  `(1 - s1) * (1 - s2)`, which leaves out occurrences where the fact is added: an add effect explains
  those). Together with the precondition prior this keeps the learned model *conservative*: with the
  right add effects, a learned state never contains a fact the real state lacks, so a plan valid
  under the learned model is also valid in reality. The price is a more verbose model: in a domain
  with one-way connections, `move(?from, ?to)` learns to delete `(connected ?to ?from)`, which is
  never true when it moves, and wherever the data has gaps the extra deletes can make goals
  unreachable.

`del_prior_weight` matters mostly for noisy data and rare evidence; with clean data, models hardly
depend on it. 0 turns the delete prior off, which is only advisable together with the assumption
`"del -> pre"` (then every delete is also a precondition and the precondition prior decides).

**`conditional_prior`** (default `True`). `False` gives ROSAME 0.3.0's precondition prior,
`prior_weight * (1 - pre)^2` on every touched proposition whatever its value.

The weights of both priors are computed without gradient: the priors shape the model but never push
the states (unknown values or a perception model) towards values that would confirm them.

**`negative_weight`** (default 1.0). The weight of the negative examples, relative to the
transitions.

**`endpoint_weight`** (γ in the paper, default 1.0). Extra weight on the terms that involve each
trace's first state (applicability of its first transition) and last state (prediction of its last
transition). Use it when those two states are known more reliably than the intermediate ones, for
example when intermediate states are predicted by a perception model but the initial and goal states
are given.

**`reduction`** (default `"transition"`). How entries from different traces are combined:

- `"transition"`: every real (transition, proposition) entry counts equally; the per-proposition
  terms are summed and divided by the number of real transitions.
- `"trace"`: each trace is averaged over its own `T × P` entries, then traces are averaged. This is
  the paper's mean squared error, and equals computing the loss for each trace separately and
  averaging.

When all traces have the same objects and length, the two differ only by a constant factor and
learn the same model. When they differ, `"trace"` gives each transition a weight of `1 / (T × P)`
for its trace, so evidence from traces with many propositions is outweighed by the prior from small
ones and spurious preconditions survive. Use `"transition"` unless you need the paper's exact
normalisation.

**Balancing transitions and negative examples.** The transitions' terms are averaged over the
transitions, and the negative term over the negative examples, so the two kinds of evidence weigh
`1 : negative_weight` however many examples of each there are: with few negative examples, each
counts for more. A kind of evidence absent from the data contributes nothing; there is no negative
term without negative examples. `learn` averages over the whole dataset. In your own loop with
mini-batches, divide by the *expected* number per batch, `rosame.utils.expected_count(total, b, B)`
for a batch of `b` of the `B` traces, so that a batch's loss has the same scale as the dataset's
(section 8).

**Why the loss does not reach zero.** With `prior_weight > 0`, the prior pulls the precondition
probability of add effects and irrelevant literals towards 1 while the data pulls it towards 0 (and
likewise for the delete prior), so the optimum is a compromise with a small positive loss. The most
likely case is still correct. Use `return_terms=True` to watch the prediction and applicability
terms.

Padding never contributes: only real propositions and real transitions count (`batch.prop_mask`,
`batch.step_mask`). The priors are summed over the propositions the action touches; for the others
`pre` and `del` are the constant 0, so including them, as the paper's formula does, would add a
constant without changing any gradient.

## 8. Batches and your own training loop

The `Grounder` turns traces into a `GroundedBatch` of index tensors; `ROSAME` grounds the whole batch
in one step.

```python
grounder = rosame.Grounder(domain)
batch = grounder.collate(objects_per_trace, actions_per_trace)
pre, add, dele = model(batch)                  # each [B, T_max, P_max]
```

`actions_per_trace[b]` may contain action calls, `None` (skip the step), indices into
`Instance(domain, objects).actions` (section 2), or the results of `grounder.ground_action`. The batch holds:

| field | shape | meaning |
|---|---|---|
| `schema` | `[B, T]` | action schema of each transition |
| `props` | `[B, T, K]` | proposition index of each slot in the trace's own proposition order |
| `slot_mask` | `[B, T, K]` | slots the schema actually has |
| `prop_mask` | `[B, P]` | real propositions of each trace |
| `step_mask` | `[B, T]` | real transitions |

`batch.touched()` gives the `[B, T, P]` propositions touched by each transition's action, and
`batch.to(device)` moves it. Padded propositions and steps of the outputs are exactly 0. Every real
entry is defined, including propositions the action does not touch (their `pre`, `add` and `del` are
constant 0), so a loss over all propositions trains whatever produced the states.

States go in a tensor `[B, T_max + 1, P_max]`:

```python
from rosame.utils import stack_padded, assemble_states
states = stack_padded([grounder.encode_state(objs, s) for s in trace_states])       # one trace: [T + 1, P]
states = stack_padded(list_of_state_tensors)                                         # batch: [B, T + 1, P_max]
```

`assemble_states(init, intermediate, final, batch.num_steps)` builds that tensor when each trace's
final state must be placed after its own last step (traces of different lengths).

A training step:

```python
loss_fn = rosame.ROSAMELoss()
for batch, states in loader:
    pre, add, dele = model(batch)
    loss = loss_fn(pre, add, dele, states[:, :-1], states[:, 1:], batch)
    optimizer.zero_grad(); loss.backward(); optimizer.step()
```

With a `DataLoader`, build the batch in the `collate_fn`; the `Grounder` holds no tensors on a
device and can be used in worker processes, and `GroundedBatch` supports `pin_memory=True`.
`rosame.utils.BucketBatchSampler(sizes, batch_size)` groups traces of similar proposition counts to
limit padding. When you accumulate gradients over several batches with `reduction="transition"`,
pass the total number of transitions as `num_transitions` so that every transition keeps the same
weight. With mini-batches, pass the expected number per batch instead:

```python
from rosame.utils import expected_count
n_pos = expected_count(total_transitions, len(batch_traces), len(all_traces))
n_neg = expected_count(total_negatives, len(batch_traces), len(all_traces))
loss = loss_fn(pre, add, dele, states[:, :-1], states[:, 1:], batch, num_transitions=n_pos)
```

**Negative examples.** `collate_negatives` groups each trace's negative examples into a batch of
their own, with the state each refers to:

```python
neg, state_index = grounder.collate_negatives(objects_per_trace, negatives_per_trace)  # [B, M]
pre_neg, _, _ = model(neg)                                                               # [B, M, P_max]
if neg.step_mask.any():
    loss = loss + loss_fn.negatives(pre_neg, states, neg, state_index, num_negatives=n_neg)
```

`negatives_per_trace[b]` holds one list per state of trace `b` (as `Trace.negatives`), or `None`.
`state_index[b, m]` is the state of trace `b` that negative example `m` refers to.

**Unknown values.** `rosame.LatentStates(states)` takes states `[B, T + 1, P]` with `NaN` for
unknown values and returns them with each unknown value replaced by a learnable probability:

```python
latent = rosame.LatentStates(states)                     # states with NaN entries
optimizer = torch.optim.Adam([{"params": model.parameters(), "lr": 1e-3},
                              {"params": latent.parameters(), "lr": 0.05}])
S = latent()                                             # known values unchanged
loss = loss_fn(pre, add, dele, S[:, :-1], S[:, 1:], batch)
```

The variables of one trace are tied together by its transitions, so keep each trace whole and keep
the same traces in the same `LatentStates` across epochs: batch by traces, never by transitions.

**Data in its own order, in your own loop.** For integer actions from your own action list, pass
`grounder.collate(objects_list, actions_list, action_orders=[order, ...])`, or convert once with
`grounder.action_index_map(objects, order)` (a LongTensor from your indices to `Instance.actions`
indices; -1 for actions that repeat an object). For tensors in your own proposition order, build
`reorder = grounder.reorderer(objects, proposition_order)` once per object set:
`reorder(x)` maps the last dimension `[..., P_data]` to `[..., P]` and is differentiable, and
`reorder.inverse(y)` maps back.

## 9. Joint training with a perception model

ROSAME's loss is differentiable in the states, so a perception network that maps observations
(images, say) to proposition probabilities can be trained jointly with the action model, as in the
ROSAME paper. The network must output, for each trace, a probability for every proposition of that
trace's object set, in the proposition order of section 2, or in its own order passed through
`grounder.reorderer(objects, its_order)` (section 8); pad to `P_max` and let the masks handle the
rest. If the first and last states of each trace are known, feed them as given states and use
`endpoint_weight` to emphasise them.

## 10. Reading and editing the learned model

```python
model.cases                     # the allowed cases, e.g. ('none', 'add', 'pre', 'pre+del', 'del')
model.case_probabilities()      # [N, C] probabilities of model.cases for each slot in model.triples
model.learned_cases()           # [N] most likely case per slot (an index into model.cases)
model.action_model()            # planning_structs.ActionModel built from the most likely cases
print(model.action_model())     # readable summary, as in section 1
```

`result.model` and `result.action_model` of `learn` are the same objects. To compare a learned model
with a reference, for example one read from a PDDL file with preconditions and effects
(`pddl.action_model`, section 3), use `planning_structs`' `ActionModel.diff`:

```python
for line in result.action_model.diff(pddl.action_model):
    print(line)                 # e.g. "move: precondition (powered) only in this model"
```

`role_probabilities()` and `learned_roles()` remain as aliases.

**Fixed literals.** You can overwrite single lifted literals of a schema, or whole schemas, with a case
of your choice; the rest of the schema is learned as usual. Use it for knowledge you have (a
precondition you know, an effect the data cannot show) or to correct a learned literal. A literal is written as its predicate over
the schema's parameters, `?xi` being the i-th parameter (as in `print(model.action_model())`);
`model.schema_literals("move")` lists a schema's literals.

```python
model.fix_literals([("move", "(connected ?x1 ?x2)")], case="pre")        # one or more literals, one case
model.fix_literals([("move", "connected", (1, 2))], case="pre")          # the same, by positions
model.fix_literals({("move", "(robot-at ?x2)"): "add",                   # each literal its own case
                    ("move", "(robot-at ?x1)"): "pre+del"})
model.fixed_literals            # {("move", "(robot-at ?x2)"): "add", ...}
model.unfix_literals([("move", "(robot-at ?x2)")])

model.fix_schemas(["load", "unload"], case="pre")   # every literal of these schemas
model.fixed_schemas             # {schema: case} for schemas all of whose literals are fixed to one case
model.unfix_schemas()           # release every fixed literal (or name schemas)
```

The case defaults to `"pre+del"` (a precondition that the action deletes) and must be one of
`model.cases`. A fixed literal outputs its case with probability exactly 1 and passes no gradient;
the network of its schema is still trained through the schema's other literals. Fixes are saved in
`model.state_dict()`. Fix before calling `learn(..., model=model)`: `learn` keeps your fixes, and for a
schema without usable transitions it fixes only the literals you have not (section 5).

Write it out:

```python
model.to_pddl(path="learned.pddl")                      # generic header, parameters ?a ?b ...
model.to_pddl(pddl_domain=pddl, path="learned.pddl")    # header and parameter names of your domain file
rosame.io.write_action_model_json(model, "learned.json")
```

`model.state_dict()` saves the network as for any PyTorch module; `ROSAME(domain)` with the same
assumptions, followed by `load_state_dict`, restores it, fixed literals included. A checkpoint of
ROSAME 0.3.0 or earlier loads into `ROSAME(domain, assumptions=rosame.DEFAULT_ASSUMPTIONS + ("del -> pre",))`.

For a single object set, the older interface is still available:
`model.set_instance(instance)` and then `model(action_indices)` returns `[len(action_indices), P]`
tensors, with indices into `instance.actions`.

## 11. Assumptions and limitations

- **STRIPS with typing.** Positive preconditions, add effects and delete effects. No negative or
  disjunctive preconditions, conditional effects, quantifiers or numeric fluents.
- **Cases.** A literal plays one of the cases the assumptions allow (section 6), the same rules for
  every literal of every schema.
- **Literals over parameters only.** A literal of an action schema can only mention the schema's
  parameters, not constants, so a precondition like `(connected ?r hub)`, with `hub` a constant,
  cannot be learned. Constants
  can still appear in states.
- **Distinct objects per parameter.** Groundings bind distinct objects to distinct parameters.
  Transitions whose action repeats an object are skipped, which can leave a schema without data if
  it is always used that way.
- **Unobserved schemas.** A schema with no usable transition is learned conservatively (every
  literal a precondition that it deletes, no add effects), or keeps its initial, random cases with
  `unobserved_schemas="init"`;
  `learn` warns and lists it in `result.stats`.
- **Unknown actions.** A transition with an unknown action (`None`) is skipped; its states still
  count for the neighbouring transitions.
- **Always-true facts.** A fact that holds before and after every observed occurrence of an action
  becomes a precondition (the precondition prior's choice). With little data this adds unnecessary
  preconditions, such as `(powered)` for `move` in section 1; more varied traces remove them.
- **Deletes need evidence.** By default an action deletes a fact without requiring it only where the
  data shows the fact true before and false after the action. With `del_prior="delete"`, facts
  false before and after every occurrence become delete effects instead (section 7).
- **Negative examples add preconditions.** They say only that some precondition fails; they never
  remove a precondition, and they say nothing about effects.

## 12. Performance

Each step evaluates every schema's network once, then grounds all transitions with one gather and
one scatter, so its cost grows with the batch size times the largest proposition count, not with the
number of possible groundings. Only actions that occur are grounded. Proposition tables are cached
per object-set signature.

Padding costs memory when object-set sizes vary a lot, since the number of propositions grows
quickly with the number of objects. Group traces of similar sizes (`BucketBatchSampler`) or rely on
`learn`'s chunking (`max_elements`).

## 13. Troubleshooting

**"no usable transitions for action schema(s) ..."**: those schemas never occur, or only with
repeated objects. By default they are learned conservatively and are in practice never applicable, so
plans that need them cannot be found; add traces where they occur with distinct objects.

**"atom(s) have no proposition in this object set"**: a state mentions an object missing from
`objects` (often a domain constant), a predicate missing from the domain, a repeated object, or the
wrong type.

**Too many preconditions**: see section 11 on always-true facts. More varied traces help, as does a
smaller `prior_weight` when the data is clean.

**Plans of the learned model fail in reality**: usually a missing delete effect (a fact the action
deletes was never seen true before it) or a missing precondition. `del_prior="delete"` learns the
conservative model (section 7); varied traces, negative examples and `fix_literals` (section 10)
help too.

**Too many delete effects** (with `del_prior="delete"`): that prior's choice for facts false before
and after. Use the default `"no_delete"`, or add the assumption `"del -> pre"` so that only
preconditions can be deleted.

**Learned literals you know are wrong**: fix them with `model.fix_literals` and train again with
`learn(..., model=model)` (section 10).

**Different results across seeds**: usually a schema with little or no data; check
`result.stats["transitions_per_schema"]`.

## 14. Upgrading from 0.3.0

Code written for 0.3.0 runs unchanged, with two exceptions: `rosame.ROLES` is removed (use
`model.cases` or `rosame.ALL_CASES`), and a 0.3.0 checkpoint loads only into a model with 0.3.0's
four cases (below). Learned models can differ, because the defaults changed:

| | 0.3.0 | 0.4.0 default |
|---|---|---|
| cases per literal | four (none, add, pre, pre+del) | five: also `del`, a delete without a precondition (section 6) |
| precondition prior | at every occurrence of the action | only where the fact is true before (`conditional_prior=True`) |
| delete prior | none | `del_prior="no_delete"`, `del_prior_weight=0.2`: deletes only where the data shows them (section 7) |
| schemas without usable transitions | random initial cases | every literal a precondition that the action deletes (`unobserved_schemas="conservative"`, section 5) |
| learning rate of unknown values | (no unknown values) | `lr_states=0.05` |

On the 20 domains of the AMLGym benchmark (5 seeds), the 0.4.0 defaults learned models that were
on average at least as accurate as 0.3.0's, with fewer false plans. The gains come
from schemas without usable data, which no longer keep random cases, and from deletes without
preconditions that the data supports.

To reproduce 0.3.0 exactly (same networks, training and results), and to load 0.3.0 checkpoints:

```python
import torch

result = rosame.learn(domain, traces,
                      assumptions=rosame.DEFAULT_ASSUMPTIONS + ("del -> pre",),
                      loss=rosame.ROSAMELoss(conditional_prior=False, del_prior_weight=0),
                      unobserved_schemas="init")
model = rosame.ROSAME(domain, assumptions=rosame.DEFAULT_ASSUMPTIONS + ("del -> pre",))
model.load_state_dict(torch.load("checkpoint_0.3.0.pt"))
```

New in 0.4.0, all optional: negative examples and partially observed states (section 4),
assumption rules (section 6), fixed literals (section 10), and `rosame.LatentStates` and
`Grounder.collate_negatives` for your own loops (section 8). The [changelog](../CHANGELOG.md) lists
every change.
