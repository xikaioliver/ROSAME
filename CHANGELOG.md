# Changelog

All notable changes to this package are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.4.0] - 2026-12-21

Negative examples, partially observed states, configurable cases, new priors, and fixed literals.
Requires `planning-structs` 0.3.0. Learned models can differ from 0.3.0's, because the defaults
changed; the settings under "Migration" reproduce 0.3.0 exactly.

### Added
- **Negative examples**: actions known not to be applicable in a state, given per state in
  `planning_structs.Trace.negatives`. Their loss is `negative_weight * P(applicable)^2` with
  `P(applicable) = prod_j (1 - pre_j (1 - s_j))` (`rosame.negative_loss`,
  `rosame.applicability_probability`, `ROSAMELoss.negatives`, `Grounder.collate_negatives`).
  A negative example on its own (a state and an action not applicable in it) is a trace with that
  one state, no executed actions and the action in `negatives`.
- **Partially observed states**: unknown values (`planning_structs.PartialState`, a `None` state,
  or `NaN` entries in vectors), distinct from known probabilities. `learn` gives each a learnable
  value fitted jointly with the model and returns the completed states in `LearnResult.states`
  (`rosame.LatentStates`, `learn(..., lr_states=0.05)`, `missing_propositions="unknown"`).
- **Configurable cases**: a literal's case is any combination of precondition, add and delete effect
  allowed by assumption rules, written as strings (`"not (pre and add)"`, `"del -> pre"`, ...) or
  functions (`rosame.allowed_cases`, `rosame.DEFAULT_ASSUMPTIONS`, `rosame.ALL_CASES`,
  `ROSAME(..., assumptions=...)`, `learn(..., assumptions=...)`). `ROSAME.cases`,
  `case_probabilities()` and `learned_cases()`.
- Next-state inference that is exact for any set of cases, including add and delete together.
- **Delete prior** for facts false before an action, which the data cannot decide once a delete no
  longer needs a precondition: `ROSAMELoss(del_prior_weight=0.2, del_prior="no_delete")` (default)
  prefers no delete, `del_prior_weight * (1 - s1) * del^2`, so deletes without preconditions are
  learned only where the data shows them; `del_prior="delete"` prefers a delete for facts false
  before and after, `del_prior_weight * (1 - s1)(1 - s2)(1 - del)^2`, which keeps learned states
  within the real ones (a conservative model whose plans are valid in reality).
- `ROSAMELoss(conditional_prior=...)` and `negative_weight`; `rosame.utils.expected_count` for
  mini-batch normalisation.
- **Fixed literals**: `ROSAME.fix_literals` fixes chosen lifted literals of a schema to a case, given
  as `(schema, "(pred ?x2 ?x1)")` or `(schema, pred, positions)`, one case for all or a dict
  `{literal: case}`; the rest of the schema is learned. `unfix_literals`, `fixed_literals`,
  `schema_literals`, and `fix_schemas`, `unfix_schemas`, `fixed_schemas` for whole schemas. Fixed
  literals output their case with probability 1, are not trained and are saved in checkpoints;
  `learn` never changes them.
- `learn(..., unobserved_schemas="conservative" | "init")` and `stats["fixed_schemas"]` (below).
- JSON-lines traces store partial states (`{"partial": {...}}`), unknown states and entries
  (`null`) and `"negatives"`.

### Changed
- **Default cases**: five (none, add, pre, pre+del, del) instead of four: a delete effect no longer
  needs a precondition. Networks output one value per allowed case, so checkpoints of 0.3.0 load only
  into a model with 0.3.0's rules (below).
- **Precondition prior** applies where the fact is true before the action (weight `s1`), instead of
  on every occurrence. Prior weights are computed without gradient, so the priors never push the
  states.
- **Schemas without any usable transition** are learned conservatively by default (every literal a
  precondition that the action deletes, no add effects), instead of keeping their random initial
  cases; `learn` releases them when data for them arrives.
- Transitions' terms are averaged over transitions and negative examples over negative examples,
  so the two kinds of evidence weigh `1 : negative_weight`; a kind absent from the data contributes
  nothing.
- `learn` keeps traces whole when chunking, and accepts traces with negative examples but no
  transitions.
- User guide: a complete first example, a guide to choosing settings, and a section on upgrading.
- Requires `planning-structs>=0.3.0,<0.4`.

### Removed
- `rosame.ROLES` (use `model.cases` or `rosame.ALL_CASES`). `role_probabilities()` and
  `learned_roles()` remain as aliases of `case_probabilities()` and `learned_cases()`.

### Migration
To reproduce 0.3.0 exactly (same networks, training and results, and to load its checkpoints):

```python
rosame.learn(domain, traces, assumptions=rosame.DEFAULT_ASSUMPTIONS + ("del -> pre",),
             loss=rosame.ROSAMELoss(conditional_prior=False, del_prior_weight=0),
             unobserved_schemas="init")
```

## [0.3.0] - 2026-11-06

Data in its own order, and planning objects as inputs. Everything is optional: existing code and
learned results are unchanged.

### Added
- Traces may declare the order of their data (`planning_structs.Trace.proposition_order` and
  `action_order`, from `planning-structs` 0.2.0): vector states are reordered into the package's
  proposition order, and integer actions are looked up in the trace's own action list. Duplicates
  are errors; propositions the order does not name are errors unless
  `learn(..., missing_propositions="zero")`; atoms without a proposition are dropped with a warning.
- `Grounder.reorderer(objects, proposition_order)`: a differentiable reordering (and its inverse) of
  the last dimension of tensors, e.g. for a perception network that keeps its own output order.
- `Grounder.action_index_map(objects, action_order)`: maps a data's own action indices to
  `Instance.actions` indices (-1 for actions that repeat an object).
- `Grounder.collate(..., action_orders=...)` and `Grounder.ground_index`.
- `planning_structs.Action` and `Proposition` objects are accepted wherever actions and atoms are.
- `learn` accepts integer actions (indices into `action_order`, or into `Instance.actions`).
- JSON-lines traces may store vector states with `"proposition_order"` and integer actions with
  `"action_order"`.

### Changed
- Requires `planning-structs>=0.2.0,<0.3`.

## [0.2.0] - 2026-11-06

The planning structures now live in their own package,
[`planning-structs`](https://github.com/xikaioliver/planning-structs) (imported as `planning_structs`),
which ROSAME depends on and installs automatically.

### Changed
- **Breaking:** `Domain`, `Type`, `Predicate`, `ActionSchema`, `Instance`, `Object`, `Proposition`,
  `Action`, `ActionModel` and `Trace` are imported from `planning_structs` instead of `rosame`. Code
  written for 0.1.0 can keep requiring `rosame==0.1.0`.

### Removed
- The module `rosame.planning_structs` and the top-level names `rosame.Domain`, `rosame.Instance`,
  `rosame.ActionModel`, `rosame.ActionSchema`, `rosame.Predicate`, `rosame.Type` and `rosame.Trace`.

### Migration
- `from rosame import Domain, Trace` → `from planning_structs import Domain, Trace`
- `from rosame.planning_structs import Instance` → `from planning_structs import Instance`

The model, grounding, losses, `learn`, `rosame.io` and saved checkpoints are unchanged.

## [0.1.0] - 2026-11-05

First release as a Python package.

### Added
- `rosame.ROSAME`: lifted probabilistic action model as a PyTorch module, grounding whole batches of
  traces at once, including traces with different object sets and different lengths.
- `rosame.Grounder` and `rosame.GroundedBatch`: grounding of observed actions only (no enumeration of
  all groundings), proposition tables cached per object-set signature, and masks for padding.
- `rosame.ROSAMELoss` / `rosame.rosame_loss`: the ICAPS 2024 objective for padded batches, with
  `prior_weight`, `endpoint_weight` and the `"transition"` / `"trace"` reductions.
- `rosame.learn`: training on symbolic or probabilistic traces in one call.
- `rosame.planning_structs`: typed STRIPS domains, instances and discrete action models.
- `rosame.io`: PDDL domains, problems and models; JSON domain specifications, objects, models and
  JSON-lines traces.

### Changed (compared with the code of the ICAPS 2024 paper)
- Domain specifications list parameter types in order (the earlier format grouped them by type).
- Grounded actions of an `Instance` are built on first use.
