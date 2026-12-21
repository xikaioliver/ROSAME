"""
ROSAME: a lifted, probabilistic action model as a PyTorch module.

For every action schema, a small network (PAM) outputs a categorical distribution over the allowed
*cases* of each of the schema's (predicate, binding) slots. A case combines three roles, pre, add and
del; the allowed cases are those satisfying the model's assumptions (rosame.cases), by default

    "not (pre and add)", "not (add and del)"  ->  cases none, add, pre, pre+del, del

From the case probabilities p_c follow, per slot (joint probabilities, never products of marginals):

    pre = sum of p_c over cases with pre       add = sum of p_c over cases with add
    del = sum of p_c over cases with del and without add      ("made false by the action")

which give the STRIPS next state exactly for any set of cases: P(s' = 1) = s (1 - del) + (1 - s) add.
Grounding (rosame.grounding) turns these lifted values into vectors over each trace's propositions;
ROSAME does this for a whole batch of traces with different object sets at once.

ROSAME contains no loss: it returns grounded (pre, add, del) vectors, so any objective can be used.
The objective of the ROSAME paper is rosame.losses.ROSAMELoss.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from rosame.cases import CASE_ROLES, DEFAULT_ASSUMPTIONS, Rule, allowed_cases, case_matrix
from rosame.grounding import GroundedBatch, Grounder, lifted_slots, schema_triple_table
from planning_structs.action_model import ActionModel
from planning_structs.domain import ActionSchema, Domain, Predicate
from planning_structs.instance import Instance

Triple = Tuple[ActionSchema, Predicate, Tuple[int, ...]]


class PAMNetwork(nn.Module):
    """Probabilistic action model network of one action schema: maps one input vector per slot to
    one logit per allowed case. Inputs are fixed random vectors by default (trainable_inputs=True
    learns them)."""

    def __init__(self, num_triples: int, dim: int = 128, hidden: int = 128, depth: int = 2,
                 dropout: float = 0.0, trainable_inputs: bool = False, use_layernorm: bool = True,
                 num_cases: int = 4):
        super().__init__()
        self.num_triples = num_triples
        w = torch.randn(num_triples, dim)
        if trainable_inputs:
            self.inputs = nn.Parameter(w)
        else:
            self.register_buffer("inputs", w)
        layers: List[nn.Module] = []
        in_d = dim
        for _ in range(max(depth - 1, 0)):
            layers += [nn.Linear(in_d, hidden), nn.ReLU(inplace=True)]
            if dropout > 0:
                layers += [nn.Dropout(dropout)]
            in_d = hidden
        layers += [nn.Linear(in_d, num_cases)]
        self.mlp = nn.Sequential(*layers)
        self.ln = nn.LayerNorm(dim) if use_layernorm else nn.Identity()

    def forward(self) -> torch.Tensor:
        """Case logits [num_triples, num_cases]."""
        return self.mlp(self.ln(self.inputs))


class DomainWrapper(nn.Module):
    """One PAMNetwork per action schema, and the fixed order of all lifted slots ("triples")."""

    def __init__(self, domain: Domain, pam_dim: int = 128, pam_hidden: int = 128, pam_depth: int = 3,
                 pam_dropout: float = 0.0, trainable_inputs: bool = False, use_layernorm: bool = True,
                 cases: Tuple[str, ...] = allowed_cases(DEFAULT_ASSUMPTIONS)):
        super().__init__()
        self.domain = domain
        self.cases = tuple(cases)
        self.register_buffer("case_matrix", case_matrix(self.cases), persistent=False)
        self.triples: List[Triple] = [(a, p, x) for a, slots in lifted_slots(domain).items() for p, x in slots]
        self._schema_to_triple_idxs: Dict[ActionSchema, List[int]] = {}
        for tidx, (a, _, _) in enumerate(self.triples):
            self._schema_to_triple_idxs.setdefault(a, []).append(tidx)
        self._schema_to_pam = nn.ModuleDict({
            a.name: PAMNetwork(len(self._schema_to_triple_idxs.get(a, [])), pam_dim, pam_hidden, pam_depth,
                               pam_dropout, trainable_inputs, use_layernorm, len(self.cases))
            for a in domain.action_schemas})
        # Per lifted slot, the index of a case it is fixed to (-1: learned). Fixed slots output that case
        # with probability 1 and pass no gradient to their network. fixed_by_learn marks the slots that
        # learn() fixed (schemas without data), which learn() may release again; other fixes are the user's.
        self.register_buffer("fixed_case", torch.full((len(self.triples),), -1, dtype=torch.long))
        self.register_buffer("fixed_by_learn", torch.zeros(len(self.triples), dtype=torch.bool))
        self._any_fixed = False

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if prefix + "fixed_case" not in state_dict:    # checkpoints of ROSAME 0.3.0 and earlier
            state_dict[prefix + "fixed_case"] = torch.full_like(self.fixed_case, -1)
        if prefix + "fixed_by_learn" not in state_dict:  # pre-release 0.4.0 builds: fixes were learn()'s
            state_dict[prefix + "fixed_by_learn"] = state_dict[prefix + "fixed_case"] >= 0
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self._any_fixed = bool((self.fixed_case >= 0).any())

    def pam_for(self, a: ActionSchema) -> PAMNetwork:
        return self._schema_to_pam[a.name]

    def num_triples_for(self, a: ActionSchema) -> int:
        return len(self._schema_to_triple_idxs.get(a, []))

    def logits(self) -> torch.Tensor:
        """Case logits of every lifted slot, [N, C], in triple order."""
        chunks = [self.pam_for(a)() for a in self.domain.action_schemas if self.num_triples_for(a) > 0]
        if not chunks:
            return torch.empty(0, len(self.cases), device=self.case_matrix.device)
        return torch.cat(chunks, dim=0)

    def probabilities(self) -> torch.Tensor:
        """[N, C] probability of each case per lifted slot; fixed slots are one-hot."""
        probs = F.softmax(self.logits(), dim=-1)
        if self._any_fixed:
            fixed = self.fixed_case >= 0
            one_hot = F.one_hot(self.fixed_case.clamp(min=0), len(self.cases)).to(probs.dtype)
            probs = torch.where(fixed[:, None], one_hot, probs)
        return probs

    def forward_all(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(pre, add, del) of every lifted slot, each [N]; del = P(deleted and not added)."""
        values = self.probabilities() @ self.case_matrix                       # [N, 3]
        return values[:, 0], values[:, 1], values[:, 2]


class ROSAME(nn.Module):
    """
    A lifted probabilistic action model for a Domain.

        model = ROSAME(domain)
        batch = Grounder(domain).collate(objects_per_trace, actions_per_trace)
        pre, add, dele = model(batch)          # each [B, T, P_max]; padded entries are exactly 0

    Every entry of the outputs is defined, including propositions the action does not touch (their
    pre/add/del are the constant 0), so a loss over all propositions also trains anything that
    produced the states (e.g. a perception network).

    Single-object-set use is still supported: model.set_instance(instance); model(action_indices)
    returns [len(action_indices), P] for that instance.

    Lifted literals can be fixed to a case by hand (fix_literals, fix_schemas): they then output that
    case with probability 1 and are not trained, while the rest of the model is learned.

    Args:
        domain: the typed STRIPS domain (types, predicates, action schemas).
        assumptions: rules every allowed case satisfies (rosame.cases), fixed for the model's life;
            default DEFAULT_ASSUMPTIONS ("not (pre and add)", "not (add and del)": five cases).
            ROSAME 0.3.0 used DEFAULT_ASSUMPTIONS + ("del -> pre",), whose checkpoints load with it.
        pam_dim, pam_hidden, pam_depth, pam_dropout, trainable_inputs, use_layernorm: size and options
            of the per-schema networks (see PAMNetwork).
    """

    def __init__(self, domain: Domain, pam_dim: int = 128, pam_hidden: int = 128, pam_depth: int = 3,
                 pam_dropout: float = 0.0, trainable_inputs: bool = False, use_layernorm: bool = True,
                 assumptions: Iterable[Rule] = DEFAULT_ASSUMPTIONS):
        super().__init__()
        self.assumptions = tuple(assumptions) if not isinstance(assumptions, str) else assumptions
        self.cases: Tuple[str, ...] = allowed_cases(self.assumptions)
        self.dw = DomainWrapper(domain, pam_dim, pam_hidden, pam_depth, pam_dropout, trainable_inputs, use_layernorm,
                                self.cases)
        self.triples: List[Triple] = self.dw.triples
        self.register_buffer("_schema_triples", schema_triple_table(domain), persistent=False)
        self._grounder = Grounder(domain)
        self._instance: Optional[Instance] = None

    @property
    def domain(self) -> Domain:
        return self.dw.domain

    # ----- lifted values -----

    def lifted_effects(self) -> torch.Tensor:
        """[3, N + 1]: rows pre, add, del of every lifted slot, del being P(deleted and not added);
        column 0 is a constant 0 entry used for propositions an action does not touch."""
        pre, add, dele = self.dw.forward_all()
        return F.pad(torch.stack([pre, add, dele]), (1, 0))

    def case_probabilities(self) -> torch.Tensor:
        """[N, C] probability of each case in self.cases, per lifted slot (triple order)."""
        return self.dw.probabilities()

    # ----- fixed literals -----

    @staticmethod
    def literal_str(p: Predicate, x: Tuple[int, ...]) -> str:
        """A lifted literal as text, e.g. "(connected ?x2 ?x1)": ?xi is the schema's i-th parameter."""
        return f"({p.name}{''.join(f' ?x{i}' for i in x)})"

    def schema_literals(self, schema: str) -> List[str]:
        """The lifted literals of an action schema (its slots), as text, in the model's order."""
        self._schema_names([schema])
        return [self.literal_str(p, x) for a, p, x in self.triples if a.name == schema]

    def _schema_names(self, names) -> List[str]:
        names = [names] if isinstance(names, str) else list(names)
        known = {a.name for a in self.domain.action_schemas}
        unknown = [n for n in names if n not in known]
        if unknown:
            raise ValueError(f"unknown action schema(s) {unknown}")
        return names

    def _slot_index(self, literal) -> int:
        """Index of a lifted slot given as (schema, "(pred ?x2 ?x1)") or (schema, pred, (2, 1))."""
        if isinstance(literal, tuple) and len(literal) == 2 and isinstance(literal[1], str):
            schema, text = literal
            m = re.fullmatch(r"\(\s*([^\s()]+)((?:\s+\?x\d+)*)\s*\)", text.strip())
            if m is None:
                raise ValueError(f"cannot read lifted literal {text!r}; write it as \"(predicate ?x1 ?x2)\", "
                                 f"?xi being the schema's i-th parameter")
            pred, x = m.group(1), tuple(int(t[2:]) for t in m.group(2).split())
        elif isinstance(literal, tuple) and len(literal) == 3:
            schema, pred, x = literal
            x = tuple(int(i) for i in x)
        else:
            raise TypeError(f"a lifted literal is (schema, \"(pred ?x1 ...)\") or (schema, pred, positions), "
                            f"got {literal!r}")
        self._schema_names([schema])
        for i, (a, p, xx) in enumerate(self.triples):
            if a.name == schema and p.name == pred and xx == x:
                return i
        raise ValueError(f"{schema} has no lifted literal ({pred}{''.join(f' ?x{i}' for i in x)}); its literals "
                         f"are {self.schema_literals(schema)}")

    def _set_fixed(self, idx: Iterable[int], case: Optional[str], by_learn: bool = False) -> None:
        if case is not None and case not in self.cases:
            raise ValueError(f"case {case!r} is not allowed by this model's assumptions; allowed: {self.cases}")
        value = -1 if case is None else self.cases.index(case)
        for i in idx:
            self.dw.fixed_case[i] = value
            self.dw.fixed_by_learn[i] = by_learn and case is not None
        self.dw._any_fixed = bool((self.dw.fixed_case >= 0).any())

    def fix_literals(self, literals, case: str = "pre+del") -> None:
        """Fix single lifted literals of action schemas to a case. Give the literals as a list of
        (schema, "(pred ?x2 ?x1)") or (schema, pred, (2, 1)), ?xi being the schema's i-th parameter, all
        fixed to `case`; or as a dict {literal: case} to give each its own case. A fixed literal outputs
        its case with probability 1 and is not trained; the schema's other literals are learned as usual.
        See ROSAME.schema_literals for a schema's literals."""
        items = literals.items() if isinstance(literals, dict) else [(lit, case) for lit in literals]
        resolved = [(self._slot_index(lit), c) for lit, c in items]
        for c in {c for _, c in resolved}:
            if c not in self.cases:
                raise ValueError(f"case {c!r} is not allowed by this model's assumptions; allowed: {self.cases}")
        for i, c in resolved:
            self._set_fixed([i], c)

    def unfix_literals(self, literals) -> None:
        """Let single lifted literals (same forms as fix_literals) be learned again."""
        self._set_fixed([self._slot_index(lit) for lit in literals], None)

    def fix_schemas(self, names: Iterable[str], case: str = "pre+del") -> None:
        """Fix every lifted literal of the named action schemas to one case. The default, "pre+del", is the
        conservative choice for a schema the data says nothing about: the action requires every literal
        over its parameters and deletes them all, adding nothing, so wherever it applies the real action
        applies too, and its successor state is contained in the real one."""
        names = set(self._schema_names(names))
        self._set_fixed([i for i, (a, _, _) in enumerate(self.triples) if a.name in names], case)

    def unfix_schemas(self, names: Optional[Iterable[str]] = None) -> None:
        """Let every literal of the named action schemas (default: all schemas) be learned again."""
        names = None if names is None else set(self._schema_names(names))
        self._set_fixed([i for i, (a, _, _) in enumerate(self.triples) if names is None or a.name in names], None)

    @property
    def fixed_literals(self) -> Dict[Tuple[str, str], str]:
        """{(schema, "(pred ?x1 ...)"): case} for every fixed lifted literal."""
        return {(a.name, self.literal_str(p, x)): self.cases[c]
                for (a, p, x), c in zip(self.triples, self.dw.fixed_case.tolist()) if c >= 0}

    @property
    def fixed_schemas(self) -> Dict[str, str]:
        """{schema: case} for the action schemas all of whose literals are fixed to one case."""
        cases: Dict[str, set] = {}
        for (a, _, _), c in zip(self.triples, self.dw.fixed_case.tolist()):
            cases.setdefault(a.name, set()).add(c)
        return {n: self.cases[next(iter(cs))] for n, cs in cases.items() if len(cs) == 1 and next(iter(cs)) >= 0}

    def _fix_unobserved(self, without_data: Iterable[str], case: str) -> List[str]:
        """learn(unobserved_schemas="conservative"): release the literals learn() fixed in schemas that now
        have data; fix every literal of the schemas without data that the user has not fixed. Returns the
        schemas learn() fixed literals in."""
        without_data = set(without_data)
        fixed = self.dw.fixed_case >= 0
        by_learn = self.dw.fixed_by_learn
        release = [i for i, (a, _, _) in enumerate(self.triples) if by_learn[i] and a.name not in without_data]
        self._set_fixed(release, None)
        todo = [i for i, (a, _, _) in enumerate(self.triples) if a.name in without_data and (not fixed[i] or by_learn[i])]
        self._set_fixed(todo, case, by_learn=True)
        return sorted({self.triples[i][0].name for i in todo})

    @torch.no_grad()
    def learned_cases(self) -> torch.Tensor:
        """[N] index into self.cases of the most likely case of each lifted slot."""
        return self.case_probabilities().argmax(-1)

    role_probabilities = case_probabilities        # names of ROSAME 0.3.0
    learned_roles = learned_cases

    @torch.no_grad()
    def action_model(self) -> ActionModel:
        """The discrete STRIPS model given by the most likely case of every slot."""
        model = ActionModel(self.domain)
        for (a, p, x), c in zip(self.triples, self.learned_cases().tolist()):
            pre, add, dele = CASE_ROLES[self.cases[c]]
            if pre:
                model.preconditions.setdefault(a.name, []).append((p, x))
            if add:
                model.add_effects.setdefault(a.name, []).append((p, x))
            if dele:
                model.del_effects.setdefault(a.name, []).append((p, x))
        return model

    def to_pddl(self, **kwargs) -> str:
        """The learned model as a PDDL domain (see rosame.io.write_pddl for options)."""
        from rosame.io.pddl import write_pddl
        return write_pddl(self.action_model(), **kwargs)

    # ----- grounding -----

    def forward(self, x, lifted: Optional[torch.Tensor] = None):
        """Ground a GroundedBatch -> (pre, add, del), each [*batch.schema.shape, P_max], del being
        P(deleted and not added). With an
        instance set (set_instance), x may instead be action indices into instance.actions.
        `lifted` (from lifted_effects()) reuses one network evaluation for several batches."""
        if isinstance(x, GroundedBatch):
            x = x.to(self._schema_triples.device)
            return self._ground(x.schema, x.props, x.num_props_max, lifted)
        if self._instance is None:
            raise TypeError("pass a GroundedBatch, or call set_instance(instance) before passing action indices")
        idx = torch.as_tensor([x] if isinstance(x, int) else x, dtype=torch.long).reshape(-1)
        schema, props, _ = self._grounder._dense_table(self._instance)
        dev = self._schema_triples.device
        return self._ground(schema[idx].to(dev), props[idx].to(dev), self._instance.num_propositions, lifted)

    def _ground(self, schema: torch.Tensor, props: torch.Tensor, num_props: int, lifted: Optional[torch.Tensor]):
        L = self.lifted_effects() if lifted is None else lifted
        vals = L[:, self._schema_triples[schema]]                       # [3, *, K]
        idx = props.unsqueeze(0).expand_as(vals)
        out = vals.new_zeros((3, *schema.shape, num_props)).scatter_add(-1, idx, vals)
        return out[0], out[1], out[2]

    # ----- single-instance convenience -----

    def set_instance(self, instance: Instance) -> None:
        """Use model(action_indices) with indices into instance.actions."""
        self._instance = instance

    def get_current_instance(self) -> Optional[Instance]:
        return self._instance
