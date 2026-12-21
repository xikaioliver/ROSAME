"""
Cases of a lifted slot, and the assumptions that decide which cases a model allows.

Each lifted slot (action schema, predicate, binding) plays a *case*: a combination of three yes/no
roles, `pre` (positive precondition), `add` (add effect) and `del` (delete effect). There are eight:

    ALL_CASES = ("none", "add", "pre", "pre+del", "del", "add+del", "pre+add", "pre+add+del")

An *assumption* is a rule over the three roles that every allowed case must satisfy, written as a
string or as a function of (pre, add, dele) returning a bool:

    "not (pre and add)"          a fact that is added is not also required
    "not (add and del)"          a fact is not both added and deleted
    "del -> pre"                 a deleted fact is required (ROSAME 0.3.0's third assumption)
    lambda pre, add, dele: ...   any Python predicate

String rules use the names pre, add and del, the constants true and false, the operators not, and,
or, -> (implies) and <-> (if and only if), and parentheses. Precedence from tightest: not, and, or,
->, <->; -> groups to the right. They are parsed here, never evaluated as Python.

The allowed cases are those of the eight that satisfy every rule, in the fixed order of ALL_CASES.
DEFAULT_ASSUMPTIONS keeps five cases: none, add, pre, pre+del, del. The rules of ROSAME 0.3.0,
DEFAULT_ASSUMPTIONS + ("del -> pre",), keep its four cases in its order, so its checkpoints load.

Next-state inference (STRIPS: s' = (s \\ del) | add) only needs, per slot, the probabilities of
`pre`, of `add`, and of `del and not add` ("made false by the action"); case_matrix gives them from
the case probabilities: P(s' = 1) = P(add) + s * P(not add and not del) = s * (1 - d') + (1 - s) * add
with d' = P(del and not add), exactly, for any set of cases.
"""
from __future__ import annotations

import re
from typing import Callable, Iterable, List, Sequence, Tuple, Union

import torch

ALL_CASES: Tuple[str, ...] = ("none", "add", "pre", "pre+del", "del", "add+del", "pre+add", "pre+add+del")
CASE_ROLES = {name: ("pre" in name.split("+"), "add" in name.split("+"), "del" in name.split("+")) for name in ALL_CASES}
CASE_ROLES["none"] = (False, False, False)

DEFAULT_ASSUMPTIONS: Tuple[str, ...] = ("not (pre and add)", "not (add and del)")

Rule = Union[str, Callable[[bool, bool, bool], bool]]

_TOKEN = re.compile(r"\s*(<->|->|\(|\)|[A-Za-z_]+)")


def _tokenize(rule: str) -> List[str]:
    tokens, pos = [], 0
    while pos < len(rule):
        if rule[pos:].strip() == "":
            break
        m = _TOKEN.match(rule, pos)
        if not m:
            raise ValueError(f"cannot read assumption {rule!r} at position {pos}: {rule[pos:]!r}")
        tokens.append(m.group(1))
        pos = m.end()
    return tokens


class _Parser:
    """Recursive descent over: iff := imp ('<->' imp)* ; imp := or ('->' imp)? ; or := and ('or' and)* ;
    and := not ('and' not)* ; not := 'not' not | atom ; atom := name | '(' iff ')'."""

    NAMES = {"pre": 0, "add": 1, "del": 2, "dele": 2}

    def __init__(self, rule: str):
        self.rule, self.tokens, self.i = rule, _tokenize(rule), 0

    def parse(self):
        if not self.tokens:
            raise ValueError("empty assumption")
        expr = self.iff()
        if self.i != len(self.tokens):
            raise ValueError(f"unexpected {self.tokens[self.i]!r} in assumption {self.rule!r}")
        return expr

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self, tok=None):
        t = self.peek()
        if t is None or (tok is not None and t != tok):
            raise ValueError(f"expected {tok or 'more'} in assumption {self.rule!r}")
        self.i += 1
        return t

    def iff(self):
        left = self.imp()
        while self.peek() == "<->":
            self.take()
            right = self.imp()
            left = (lambda a, b: lambda v: a(v) == b(v))(left, right)
        return left

    def imp(self):
        left = self.disj()
        if self.peek() == "->":
            self.take()
            right = self.imp()
            return (lambda a, b: lambda v: (not a(v)) or b(v))(left, right)
        return left

    def disj(self):
        left = self.conj()
        while self.peek() == "or":
            self.take()
            right = self.conj()
            left = (lambda a, b: lambda v: a(v) or b(v))(left, right)
        return left

    def conj(self):
        left = self.neg()
        while self.peek() == "and":
            self.take()
            right = self.neg()
            left = (lambda a, b: lambda v: a(v) and b(v))(left, right)
        return left

    def neg(self):
        if self.peek() == "not":
            self.take()
            inner = self.neg()
            return lambda v: not inner(v)
        return self.atom()

    def atom(self):
        t = self.take()
        if t == "(":
            inner = self.iff()
            self.take(")")
            return inner
        if t in self.NAMES:
            k = self.NAMES[t]
            return lambda v: v[k]
        if t in ("true", "false"):
            value = t == "true"
            return lambda v: value
        raise ValueError(f"unknown name {t!r} in assumption {self.rule!r} (use pre, add, del, true, false)")


def compile_rule(rule: Rule) -> Callable[[Tuple[bool, bool, bool]], bool]:
    """A rule as a function of the role triple (pre, add, del)."""
    if isinstance(rule, str):
        return _Parser(rule).parse()
    if callable(rule):
        return lambda v: bool(rule(*v))
    raise TypeError(f"an assumption must be a string or a function of (pre, add, dele), got {type(rule).__name__}")


def allowed_cases(assumptions: Iterable[Rule] = DEFAULT_ASSUMPTIONS) -> Tuple[str, ...]:
    """The cases satisfying every assumption, in the order of ALL_CASES.

        allowed_cases()                                    # ('none', 'add', 'pre', 'pre+del', 'del')
        allowed_cases(DEFAULT_ASSUMPTIONS + ("del -> pre",))   # ROSAME 0.3.0's four cases
        allowed_cases([])                                  # all eight
    """
    if isinstance(assumptions, str) or callable(assumptions):
        raise TypeError("assumptions must be a list of rules, e.g. ['not (pre and add)']")
    rules = [compile_rule(r) for r in assumptions]
    cases = tuple(c for c in ALL_CASES if all(rule(CASE_ROLES[c]) for rule in rules))
    if not cases:
        raise ValueError(f"the assumptions {list(assumptions)} allow no case at all")
    return cases


def case_matrix(cases: Sequence[str]) -> torch.Tensor:
    """[C, 3] float: per case, whether it makes the slot a precondition, an add effect, and a fact
    made false by the action (deleted and not added). Case probabilities [N, C] @ case_matrix give
    the slots' (pre, add, d')."""
    rows = []
    for c in cases:
        pre, add, dele = CASE_ROLES[c]
        rows.append([float(pre), float(add), float(dele and not add)])
    return torch.tensor(rows)
