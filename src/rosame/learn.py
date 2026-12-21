"""
High-level learning: give a domain and traces, get a trained ROSAME and its discrete action model.

    import rosame
    result = rosame.learn(domain, traces)
    print(result.to_pddl())

Traces (planning_structs.Trace) may use different object sets and have different lengths. States may
be symbolic (sets of true atoms), probabilistic (probabilities per proposition, e.g. from a classifier
or noisy sensors), or partially observed (PartialState, None, NaN entries): unknown values are learned
jointly with the model (rosame.latent). Traces may carry negative examples, actions known not to be
applicable in a state (Trace.negatives). Everything here is a thin layer over the public building
blocks (Grounder, ROSAME, ROSAMELoss, LatentStates); write your own loop with those to customise
training, e.g. to train a perception model jointly.
"""
from __future__ import annotations

import numbers
import time
import warnings
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from rosame.grounding import GroundedAction, GroundedBatch, Grounder, _check_unique
from rosame.latent import LatentStates
from rosame.losses import ROSAMELoss
from rosame.model import ROSAME
from planning_structs.action_model import ActionModel
from planning_structs.domain import Domain
from planning_structs.trace import Trace
from rosame.utils import stack_padded


@dataclass
class LearnResult:
    """model: the trained ROSAME; history: logged losses; stats: data and training statistics;
    states: per trace, its states [T + 1, P] with the learned values filled in where they were
    unknown (None when every value was known)."""
    model: ROSAME
    history: List[Dict[str, float]] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)
    states: Optional[List[torch.Tensor]] = None

    @property
    def action_model(self) -> ActionModel:
        return self.model.action_model()

    def to_pddl(self, **kwargs) -> str:
        """See rosame.io.write_pddl."""
        return self.model.to_pddl(**kwargs)


def _numeric(v) -> bool:
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


def _vector_state(state) -> Optional[torch.Tensor]:
    """One state as a float tensor if it is given as a vector (tensor, array, or a non-empty list of
    numbers, NaN = unknown), otherwise None."""
    if isinstance(state, torch.Tensor):
        return state.float()
    if hasattr(state, "__array__"):
        return torch.as_tensor(state).float()
    if isinstance(state, (list, tuple)) and len(state) > 0 and all(_numeric(v) for v in state):
        return torch.tensor(state, dtype=torch.float)
    return None


def _vector_states(states) -> Optional[torch.Tensor]:
    """States as a float tensor [T + 1, P] if they are all given as vectors (a tensor, an array, or a
    list of numeric vectors), otherwise None."""
    if isinstance(states, torch.Tensor):
        return states.float()
    if hasattr(states, "__array__"):
        return torch.as_tensor(states).float()
    items = list(states)
    if items and all(isinstance(x, torch.Tensor) for x in items):
        return torch.stack([x.float() for x in items])
    if items and all(isinstance(x, (list, tuple)) and len(x) > 0 and all(_numeric(v) for v in x) for x in items):
        return torch.tensor(items, dtype=torch.float)
    return None


@dataclass
class EncodedTrace:
    """A trace ready for batching: objects; states [T + 1, P] (NaN = unknown); calls: T grounded
    actions (None = ignored step); negatives: T + 1 lists of grounded inapplicable actions."""
    objects: List[Tuple[str, str]]
    states: torch.Tensor
    calls: List[Optional[GroundedAction]]
    negatives: List[List[GroundedAction]]


def prepare_traces(grounder: Grounder, traces: Sequence[Trace], on_unknown: str = "warn",
                   missing: str = "error"):
    """Encode states, ground actions and negative examples. Returns (encoded, stats), encoded a list
    of EncodedTrace. Vector states follow the trace's `proposition_order` if given, integer actions
    (and negatives) its `action_order` (see Trace)."""
    encoded, counts = [], Counter()
    unlabelled = repeated = n_neg = ignored_neg = 0
    for k, tr in enumerate(traces):
        objects = [tuple(o) for o in tr.objects]
        pos = {n: i for i, (n, _) in enumerate(objects)}
        P = grounder.propositions(objects).num_props
        reorder = (grounder.reorderer(objects, tr.proposition_order, missing=missing, on_unknown=on_unknown)
                   if tr.proposition_order is not None else None)

        def as_vector(v):
            if reorder is not None:
                return reorder(v)
            if v.shape[-1] != P:
                raise ValueError(f"trace {k}: vector states have {v.shape[-1]} entries, expected {P} in the "
                                 f"package's proposition order (or give proposition_order)")
            return v

        vectors = _vector_states(tr.states)
        if vectors is not None:
            if vectors.dim() != 2:
                raise ValueError(f"trace {k}: vector states must form a [T + 1, P] array, got shape {tuple(vectors.shape)}")
            states = as_vector(vectors)
        else:
            rows = []
            for st in tr.states:
                v = _vector_state(st)
                rows.append(as_vector(v) if v is not None else grounder.encode_state(objects, st, pos, on_unknown))
            states = torch.stack(rows) if rows else torch.zeros(0, P)
        if states.shape[0] != len(tr.actions) + 1:
            raise ValueError(f"trace {k}: {states.shape[0]} states for {len(tr.actions)} actions (need T + 1)")
        known = states[~torch.isnan(states)]
        if known.numel() and (known.min() < 0 or known.max() > 1):
            raise ValueError(f"trace {k}: state values must be probabilities in [0, 1] (or NaN for unknown)")

        order = tr.action_order
        if order is not None:
            _check_unique(order, f"trace {k}: action_order")

        def ground(a) -> Optional[GroundedAction]:
            if isinstance(a, numbers.Integral) and not isinstance(a, bool):
                if order is not None:
                    if a >= len(order):
                        raise IndexError(f"trace {k}: action {a} is outside its action_order ({len(order)} actions)")
                    return grounder.ground_action(objects, order[a], pos)
                return grounder.ground_index(objects, int(a))
            return grounder.ground_action(objects, a, pos)

        calls = []
        actions = tr.actions.tolist() if isinstance(tr.actions, torch.Tensor) else tr.actions
        for a in actions:
            if a is None or (isinstance(a, numbers.Integral) and not isinstance(a, bool) and a < 0):
                calls.append(None)
                unlabelled += 1
                continue
            g = ground(a)
            repeated += g is None
            if g is not None:
                counts[grounder.schemas[g.schema].name] += 1
            calls.append(g)

        negatives = [[] for _ in range(len(actions) + 1)]
        if tr.negatives is not None:
            for t, lst in enumerate(tr.negatives):
                for a in lst:
                    g = None if a is None else ground(a)
                    if g is None:
                        ignored_neg += 1
                    else:
                        negatives[t].append(g)
                        n_neg += 1
        encoded.append(EncodedTrace(objects, states, calls, negatives))
    Ps = [e.states.shape[1] for e in encoded]
    unknown = [int(torch.isnan(e.states).sum()) for e in encoded]
    stats = {"traces": len(encoded), "transitions": sum(len(e.calls) for e in encoded),
             "used_transitions": sum(counts.values()), "ignored_unknown_action": unlabelled,
             "ignored_repeated_objects": repeated, "negatives": n_neg, "ignored_negatives": ignored_neg,
             "unknown_values": sum(unknown), "traces_with_unknown_values": sum(u > 0 for u in unknown),
             "transitions_per_schema": {a.name: counts.get(a.name, 0) for a in grounder.schemas},
             "propositions": [min(Ps, default=0), max(Ps, default=0)]}
    stats["schemas_without_data"] = [n for n, c in stats["transitions_per_schema"].items() if c == 0]
    return encoded, stats


@dataclass
class _Chunk:
    idx: List[int]                       # positions of its traces in the input
    batch: GroundedBatch
    states: torch.Tensor                 # [b, T + 1, P], NaN = unknown
    neg: Optional[GroundedBatch]
    neg_index: Optional[torch.Tensor]
    traces_with_transitions: int


def _chunks(encoded: List[EncodedTrace], grounder: Grounder, max_elements: int, device) -> List[_Chunk]:
    """Collate once: whole traces, sorted by size, packed greedily under the element budget."""
    order = sorted(range(len(encoded)), key=lambda i: encoded[i].states.numel())
    groups, cur = [], []
    cost = lambda idx: (len(idx) * max(encoded[i].states.shape[0] for i in idx)
                        * max(encoded[i].states.shape[1] for i in idx))
    for i in order:
        if cur and cost(cur + [i]) > max_elements:
            groups.append(cur)
            cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    out = []
    for idx in groups:
        objs = [encoded[i].objects for i in idx]
        gb = grounder.collate(objs, [encoded[i].calls for i in idx])
        states = stack_padded([encoded[i].states for i in idx]).to(device)
        neg = neg_index = None
        if any(any(n) for i in idx for n in encoded[i].negatives):
            neg, neg_index = grounder.collate_negatives(objs, [encoded[i].negatives for i in idx])
            neg, neg_index = neg.to(device), neg_index.to(device)
        with_t = sum(any(c is not None for c in encoded[i].calls) for i in idx)
        out.append(_Chunk(idx, gb.to(device), states, neg, neg_index, with_t))
    return out


def learn(domain: Domain, traces: Sequence[Trace], *, loss: Optional[ROSAMELoss] = None, epochs: int = 2000,
          min_epochs: int = 200, patience: int = 200, lr: float = 1e-3, lr_states: float = 0.05,
          seed: Optional[int] = 0, device: str = "cpu", max_elements: int = 4_000_000,
          model: Optional[ROSAME] = None, model_kwargs: Optional[dict] = None, assumptions=None,
          on_unknown_atom: str = "warn", missing_propositions: str = "error",
          unobserved_schemas: str = "conservative", verbose: bool = False, log_every: int = 100) -> LearnResult:
    """Train ROSAME on traces with full-batch Adam.

    loss           a ROSAMELoss (defaults: prior_weight 0.2, del_prior_weight 0.2, del_prior "no_delete",
                   conditional priors, negative_weight 1, endpoint_weight 1.0, reduction "transition")
    epochs         maximum number of optimisation steps; each step uses every trace
    min_epochs, patience
                   stop once the most likely case of every lifted slot has not changed for
                   `patience` steps, after at least `min_epochs` steps
    lr, lr_states  Adam learning rates of the model and of the latent values of unknown state entries
    seed           seed for the model initialisation (None: leave the RNG alone)
    device         e.g. "cpu" or "cuda"
    max_elements   memory budget per chunk in (states x propositions) entries; a step is split into
                   chunks of whole traces with gradient accumulation, which leaves the full-batch
                   gradient unchanged
    model          continue training an existing ROSAME instead of creating one (latent values of
                   unknown state entries always start afresh)
    model_kwargs   arguments for a new ROSAME (network sizes etc.)
    assumptions    rules for a new ROSAME's allowed cases (see rosame.cases); default DEFAULT_ASSUMPTIONS
    on_unknown_atom
                   atoms with no proposition (e.g. repeated objects): "warn", "ignore" or "raise"
    missing_propositions
                   for vector states with a proposition_order that does not name every proposition of
                   the object set: "error" (default), "zero" (filled with 0) or "unknown" (learned)
    unobserved_schemas
                   action schemas without any usable transition: "conservative" (default) fixes every
                   literal to "pre+del" (ROSAME.fix_schemas): the action requires all its literals, deletes
                   them and adds nothing, so it cannot make a plan valid that the real action would not
                   allow (in practice it is rarely applicable at all); literals fixed this way in schemas
                   that now have transitions are released and learned. If "pre+del" is not an allowed
                   case, "pre" is used. Literals you fixed yourself (ROSAME.fix_literals, fix_schemas) are
                   never changed by learn. "init" leaves every schema to its network (ROSAME 0.3.0: such a
                   schema keeps its random initial cases)

    The transitions' terms are averaged over all transitions and the negative examples' over all
    negatives (rosame.losses); a kind of evidence absent from the data contributes nothing.
    """
    if model is not None and assumptions is not None:
        raise ValueError("assumptions are fixed when a ROSAME is created; they cannot be changed for an existing model")
    if assumptions is not None and "assumptions" in (model_kwargs or {}):
        raise ValueError("give assumptions either directly or in model_kwargs, not both")
    if unobserved_schemas not in ("conservative", "init"):
        raise ValueError(f"unobserved_schemas must be 'conservative' or 'init', got {unobserved_schemas!r}")
    t0 = time.perf_counter()
    loss_fn = loss if loss is not None else ROSAMELoss()
    grounder = Grounder(domain)
    encoded, stats = prepare_traces(grounder, traces, on_unknown_atom, missing_propositions)
    if stats["used_transitions"] == 0 and stats["negatives"] == 0:
        raise ValueError("no usable transitions or negative examples")
    if stats["schemas_without_data"]:
        what = ("they are learned conservatively (every literal a precondition that the action deletes, no "
                "add effects), so they are applicable at most where every literal holds; pass "
                "unobserved_schemas='init' to keep their initial cases" if unobserved_schemas == "conservative"
                else "their learned cases only reflect the initialisation and any negative examples")
        warnings.warn(f"no usable transitions for action schema(s) {stats['schemas_without_data']}; {what}",
                      stacklevel=2)
    if stats["ignored_repeated_objects"] or stats["ignored_negatives"]:
        warnings.warn(f"{stats['ignored_repeated_objects']} transition(s) and {stats['ignored_negatives']} negative "
                      f"example(s) ignored because their action repeats an object (ROSAME binds distinct objects to "
                      f"distinct parameters)", stacklevel=2)

    if model is None:
        kwargs = dict(model_kwargs or {})
        if assumptions is not None:
            kwargs["assumptions"] = assumptions
        if seed is not None:
            torch.manual_seed(seed)
        model = ROSAME(domain, **kwargs)
    if unobserved_schemas == "conservative":
        stats["fixed_schemas"] = model._fix_unobserved(stats["schemas_without_data"],
                                                       "pre+del" if "pre+del" in model.cases else "pre")
    else:
        stats["fixed_schemas"] = []
    stats["fixed_literals"] = len(model.fixed_literals)
    model = model.to(device)
    chunks = _chunks(encoded, grounder, max_elements, device)
    latents = [LatentStates(c.states) if bool(torch.isnan(c.states).any()) else None for c in chunks]
    n_real, n_neg = stats["used_transitions"], stats["negatives"]
    n_trace_level = max(1, sum(c.traces_with_transitions for c in chunks))
    groups = [{"params": model.parameters(), "lr": lr}]
    latent_params = [p for lat in latents if lat is not None for p in lat.parameters()]
    if latent_params:
        groups.append({"params": latent_params, "lr": lr_states})
    opt = torch.optim.Adam(groups)

    history, last, stable, epoch = [], model.learned_cases(), 0, 0
    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        totals = Counter()
        for c, latent in zip(chunks, latents):
            S = latent() if latent is not None else c.states
            lifted = model.lifted_effects()
            pre, add, dele = model(c.batch, lifted=lifted)
            s1, s2 = S[:, :-1], S[:, 1:]
            if loss_fn.reduction == "transition":
                terms = loss_fn(pre, add, dele, s1, s2, c.batch, num_transitions=n_real, return_terms=True)
            else:
                scale = c.traces_with_transitions / n_trace_level
                terms = {k: v * scale for k, v in loss_fn(pre, add, dele, s1, s2, c.batch, return_terms=True).items()}
            if c.neg is not None:
                pre_n, _, _ = model(c.neg, lifted=lifted)
                terms["negative"] = loss_fn.negatives(pre_n, S, c.neg, c.neg_index, num_negatives=n_neg)
                terms["loss"] = terms["loss"] + terms["negative"]
            terms["loss"].backward()
            totals.update({k: v.item() for k, v in terms.items()})
        opt.step()
        cases = model.learned_cases()
        stable = stable + 1 if torch.equal(cases, last) else 0
        last = cases
        done = epoch >= min_epochs and stable >= patience
        if epoch == 1 or epoch % log_every == 0 or done or epoch == epochs:
            history.append({"epoch": epoch, **dict(totals)})
            if verbose:
                print(f"epoch {epoch:5d}  loss {totals['loss']:.6f}  (prediction {totals['prediction']:.6f}, "
                      f"applicability {totals['applicability']:.6f}, prior {totals['prior']:.6f}, "
                      f"del prior {totals['del_prior']:.6f}, negative {totals.get('negative', 0.0):.6f})  "
                      f"cases unchanged for {stable}")
        if done:
            break

    result_states = None
    if any(lat is not None for lat in latents):
        result_states = [None] * len(encoded)
        with torch.no_grad():
            for c, latent in zip(chunks, latents):
                S = (latent() if latent is not None else c.states).cpu()
                for row, i in enumerate(c.idx):
                    T1, P = encoded[i].states.shape
                    result_states[i] = S[row, :T1, :P].clone()
    stats.update(epochs=epoch, stopped_early=epoch < epochs, chunks=len(chunks),
                 seconds=round(time.perf_counter() - t0, 2))
    return LearnResult(model.eval(), history, stats, result_states)
