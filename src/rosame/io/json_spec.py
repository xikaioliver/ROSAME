"""
JSON input and output.

Domain specification (read_domain_json / write_domain_json):

    {"name": "switches",
     "types":          [{"name": "room", "parent": null}, {"name": "switch", "parent": "device"}, ...],
     "predicates":     [{"name": "in", "types": ["device", "room"]}, ...],
     "action_schemas": [{"name": "turn-on", "types": ["switch", "room"]}, ...]}

("actions" is accepted in place of "action_schemas". Types whose parent is null are placed under
"object".)

Objects (read_objects_json / write_objects_json):   {"objects": [{"name": "r1", "type": "room"}, ...]}

Traces, one JSON object per line (read_traces_jsonl / write_traces_jsonl):

    {"objects": [["r1", "room"], ["r2", "room"], ["s1", "switch"]],
     "states":  [["(robot-at r1)", "(connected r1 r2)"], {"(robot-at r2)": 0.9, "(on s1)": 0.1}, ...],
     "actions": ["(move r1 r2)", ...]}

A state is a list of true atoms (all others false), an object {atom: probability} (unlisted atoms
probability 0), {"partial": {atom: probability}} (unlisted atoms unknown), or null (nothing known);
an action may be null (unknown). Optionally, "negatives" holds one list per state of actions known not
to be applicable in it, "proposition_order" names the entries of states given as vectors (null =
unknown entry), and "action_order" the actions that integer actions refer to (see
planning_structs.Trace).

Learned model (write_action_model_json / read_action_model_json): per action schema, its
parameter types and its precondition / add / delete literals as [predicate, [parameter positions]].
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import torch

from planning_structs.action_model import ActionModel
from planning_structs.domain import Domain

Source = Union[str, Path]


def _write(text: str, path: Optional[Source]) -> str:
    if path is not None:
        Path(path).write_text(text)
    return text


# ----- domains -----

def read_domain_json(path: Source) -> Domain:
    spec = json.loads(Path(path).read_text())
    actions = spec.get("action_schemas", spec.get("actions"))
    if not isinstance(spec.get("types"), list) or not isinstance(spec.get("predicates"), list) or not isinstance(actions, list):
        raise ValueError("domain JSON needs lists 'types', 'predicates' and 'action_schemas'")
    return Domain([(t["name"], t.get("parent")) for t in spec["types"]],
                  [(p["name"], p.get("types", [])) for p in spec["predicates"]],
                  [(a["name"], a.get("types", [])) for a in actions], name=spec.get("name"))


def write_domain_json(domain: Domain, path: Optional[Source] = None) -> str:
    depth = lambda t: 0 if t.parent is None else 1 + depth(t.parent)
    types = [{"name": t.name, "parent": t.parent.name if t.parent else None}
             for t in sorted(domain.types_set, key=lambda t: (depth(t), t.name))]
    payload = {"name": domain.name, "types": types,
               "predicates": [{"name": p.name, "types": [t.name for t in p.types]} for p in domain.predicates],
               "action_schemas": [{"name": a.name, "types": [t.name for t in a.types]} for a in domain.action_schemas]}
    return _write(json.dumps(payload, indent=2) + "\n", path)


# ----- objects -----

def read_objects_json(path: Source) -> List[Tuple[str, str]]:
    spec = json.loads(Path(path).read_text())
    return [(o["name"], o["type"]) for o in spec["objects"]]


def write_objects_json(objects: Sequence[Tuple[str, str]], path: Optional[Source] = None) -> str:
    return _write(json.dumps({"objects": [{"name": n, "type": t} for n, t in objects]}, indent=2) + "\n", path)


# ----- learned models -----

def write_action_model_json(model, path: Optional[Source] = None) -> str:
    """A learned model (ROSAME or ActionModel) as JSON."""
    am: ActionModel = model.action_model() if callable(getattr(model, "action_model", None)) else model
    lits = lambda ls: [[p.name, list(x)] for p, x in ls]
    payload = {"domain": am.domain.name, "actions": [
        {"name": a.name, "parameters": [t.name for t in a.types],
         "preconditions": lits(am.schema(a.name)[0]), "add": lits(am.schema(a.name)[1]),
         "delete": lits(am.schema(a.name)[2])} for a in am.domain.action_schemas]}
    return _write(json.dumps(payload, indent=2) + "\n", path)


def read_action_model_json(path: Source, domain: Domain) -> ActionModel:
    spec = json.loads(Path(path).read_text())
    am = ActionModel(domain)
    for a in spec["actions"]:
        for key, book in (("preconditions", am.preconditions), ("add", am.add_effects), ("delete", am.del_effects)):
            for pname, x in a.get(key, []):
                p = domain.get_predicate(pname)
                if p is None:
                    raise ValueError(f"unknown predicate '{pname}'")
                book.setdefault(a["name"], []).append((p, tuple(x)))
    return am


# ----- traces -----

def _read_state(x):
    from planning_structs import PartialState
    if x is None:
        return None
    if isinstance(x, dict) and set(x) == {"partial"}:
        return PartialState(x["partial"])
    if isinstance(x, list) and x and all(v is None or (isinstance(v, (int, float)) and not isinstance(v, bool)) for v in x) \
            and any(v is not None for v in x):
        return [float("nan") if v is None else v for v in x]
    if isinstance(x, list) and x and all(v is None for v in x):
        return [float("nan")] * len(x)
    return x


def read_traces_jsonl(path: Source):
    from planning_structs import Trace
    traces = []
    for k, line in enumerate(Path(path).read_text().splitlines()):
        if not line.strip():
            continue
        d = json.loads(line)
        try:
            traces.append(Trace(objects=[tuple(o) if isinstance(o, list) else (o["name"], o["type"]) for o in d["objects"]],
                                states=[_read_state(x) for x in d["states"]], actions=d["actions"],
                                proposition_order=d.get("proposition_order"), action_order=d.get("action_order"),
                                negatives=d.get("negatives")))
        except KeyError as e:
            raise ValueError(f"line {k + 1}: missing key {e.args[0]!r}") from None
    return traces


def write_traces_jsonl(traces, path: Source, domain: Optional[Domain] = None) -> None:
    """Write traces as JSON lines. Vector states are written as vectors (null for unknown entries)
    when the trace has a proposition_order; otherwise they need `domain` (to name the propositions)
    and are written as {atom: probability} for their non-zero entries, or as {"partial": {...}} with
    every known entry when some are unknown (NaN). Integer actions, negatives and action_order are kept."""
    import math
    from planning_structs import PartialState
    from rosame.grounding import Grounder, atom_str, parse_atom
    from rosame.learn import _vector_state
    grounder = Grounder(domain) if domain is not None else None
    name = lambda a: atom_str(parse_atom(a))
    action = lambda a: a if a is None or (isinstance(a, int) and not isinstance(a, bool)) else name(a)
    num = lambda v: None if math.isnan(v) else round(float(v), 6)
    with open(path, "w") as f:
        for tr in traces:
            record = {"objects": [list(o) for o in tr.objects]}
            rows = list(tr.states) if not isinstance(tr.states, torch.Tensor) else list(tr.states)
            keys = None
            states = []
            for st in rows:
                v = _vector_state(st)
                if st is None:
                    states.append(None)
                elif isinstance(st, PartialState):
                    states.append({"partial": {name(a): float(p) for a, p in st.items()}})
                elif v is not None and tr.proposition_order is not None:
                    states.append([num(x) for x in v.tolist()])
                elif v is not None:
                    if grounder is None:
                        raise ValueError("vector states without a proposition_order need the domain to be written")
                    if keys is None:
                        inst = grounder.instance(tr.objects)
                        names = [n for n, _ in tr.objects]
                        pos = {o: i for i, o in enumerate(inst.objects)}
                        keys = [atom_str((p.predicate.name, tuple(names[pos[o]] for o in p.args))) for p in inst.propositions]
                    vals = v.tolist()
                    if any(math.isnan(x) for x in vals):
                        states.append({"partial": {keys[j]: round(float(x), 6) for j, x in enumerate(vals) if not math.isnan(x)}})
                    else:
                        states.append({keys[j]: round(float(x), 6) for j, x in enumerate(vals) if x})
                elif isinstance(st, dict):
                    states.append({name(a): float(p) for a, p in st.items()})
                else:
                    states.append([name(a) for a in st])
            record["states"] = states
            if tr.proposition_order is not None:
                record["proposition_order"] = [name(a) for a in tr.proposition_order]
            actions = tr.actions.tolist() if isinstance(tr.actions, torch.Tensor) else tr.actions
            record["actions"] = [action(a) for a in actions]
            if tr.action_order is not None:
                record["action_order"] = [name(a) for a in tr.action_order]
            if tr.negatives is not None:
                record["negatives"] = [[action(a) for a in lst] for lst in tr.negatives]
            f.write(json.dumps(record) + "\n")
