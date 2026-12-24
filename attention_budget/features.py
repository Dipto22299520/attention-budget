"""Structural description of a correct program, independent of how it behaves.

Each program gets
  ast_hash : hash of the AST with local names and literal values erased (finest level)
  features : the set of constructs and APIs it uses
  approach : `features` minus input/output boilerplate. Diversity, coverage and the ban
             experiment all work on this set.

Feature names are prefixed: `c:` construct, `m:` imported module, `f:` qualified call into a
module (`f:itertools.permutations`), `b:` builtin call, `a:` method name (`a:sort`).
"""
from __future__ import annotations

import ast
import warnings

# Human and model programs often hold odd escapes; parsing them is fine.
warnings.filterwarnings("ignore", category=SyntaxWarning)
import hashlib
import builtins
import re

BUILTINS = set(dir(builtins))

# Calls every competitive-programming solution makes regardless of approach.
BOILERPLATE = {
    "b:input", "b:print", "b:int", "b:str", "b:float", "b:map", "b:list", "b:range", "b:len",
    "b:open", "b:exit", "b:tuple", "b:quit",
    "a:split", "a:strip", "a:rstrip", "a:readline", "a:readlines", "a:read", "a:write", "a:append",
    "a:setrecursionlimit", "a:buffer", "a:decode", "a:splitlines", "a:flush",
    "m:sys", "f:sys.exit", "f:sys.setrecursionlimit", "f:sys.stdin.readline", "f:sys.stdin.read",
    "f:sys.stdin.readlines", "f:sys.stdout.write", "f:sys.stdin.buffer.readline",
    "f:sys.stdin.buffer.read", "c:def", "c:main_guard",
}


def _qualname(node, aliases: dict) -> str | None:
    """`np.sort` -> `numpy.sort` when `np` came from an import."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id not in aliases:
        return None
    return ".".join([aliases[node.id]] + parts[::-1])


class _Walker(ast.NodeVisitor):
    def __init__(self):
        self.f: set[str] = set()
        self.aliases: dict[str, str] = {}
        self.funcs: list[str] = []
        self.loop_depth = 0

    def add(self, x):
        self.f.add(x)

    def visit_Import(self, n):
        for a in n.names:
            self.add("m:" + a.name.split(".")[0])
            self.aliases[a.asname or a.name.split(".")[0]] = a.asname and a.name or a.name.split(".")[0]
        self.generic_visit(n)

    def visit_ImportFrom(self, n):
        mod = n.module or ""
        self.add("m:" + mod.split(".")[0])
        for a in n.names:
            self.aliases[a.asname or a.name] = f"{mod}.{a.name}"
        self.generic_visit(n)

    def _loop(self, n, kind):
        self.add(kind)
        if self.loop_depth >= 1:
            self.add("c:nested_loop")
        self.loop_depth += 1
        self.generic_visit(n)
        self.loop_depth -= 1

    def visit_For(self, n):
        self._loop(n, "c:for")

    def visit_While(self, n):
        self._loop(n, "c:while")

    def _func(self, n):
        self.add("c:def")
        self.funcs.append(n.name)
        self.generic_visit(n)
        self.funcs.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = _func

    def visit_Lambda(self, n):
        self.add("c:lambda")
        self.generic_visit(n)

    def visit_ListComp(self, n):
        self.add("c:comprehension")
        self.generic_visit(n)

    visit_SetComp = visit_GeneratorExp = visit_ListComp

    def visit_DictComp(self, n):
        self.add("c:comprehension")
        self.add("c:dict")
        self.generic_visit(n)

    def visit_Dict(self, n):
        self.add("c:dict")
        self.generic_visit(n)

    def visit_Set(self, n):
        self.add("c:set")
        self.generic_visit(n)

    def visit_ClassDef(self, n):
        self.add("c:class")
        self.generic_visit(n)

    def visit_Try(self, n):
        self.add("c:try")
        self.generic_visit(n)

    visit_TryStar = visit_Try

    def visit_Yield(self, n):
        self.add("c:generator")
        self.generic_visit(n)

    visit_YieldFrom = visit_Yield

    def visit_IfExp(self, n):
        self.add("c:ternary")
        self.generic_visit(n)

    def visit_NamedExpr(self, n):
        self.add("c:walrus")
        self.generic_visit(n)

    def visit_Global(self, n):
        self.add("c:global")

    visit_Nonlocal = visit_Global

    def visit_Subscript(self, n):
        if isinstance(n.slice, ast.Slice):
            self.add("c:slice")
            if n.slice.step is not None:
                self.add("c:slice_step")
        self.generic_visit(n)

    def visit_BinOp(self, n):
        if isinstance(n.op, (ast.LShift, ast.RShift, ast.BitAnd, ast.BitOr, ast.BitXor)):
            self.add("c:bitwise")
        self.generic_visit(n)

    def visit_If(self, n):
        t = n.test
        if (isinstance(t, ast.Compare) and isinstance(t.left, ast.Name) and t.left.id == "__name__"):
            self.add("c:main_guard")
        self.generic_visit(n)

    def visit_Call(self, n):
        fn = n.func
        if isinstance(fn, ast.Name):
            if fn.id in self.funcs:
                self.add("c:recursion")
            elif fn.id in self.aliases:
                q = self.aliases[fn.id]
                self.add("f:" + q)
                self.add("m:" + q.split(".")[0])
            elif fn.id in BUILTINS:
                self.add("b:" + fn.id)
        elif isinstance(fn, ast.Attribute):
            q = _qualname(fn, self.aliases)
            self.add("f:" + q if q else "a:" + fn.attr)
        self.generic_visit(n)


# Semantic groups that the ban experiment and the reader care about.
def _derived(f: set[str]) -> set[str]:
    out = set()
    if "b:sorted" in f or "a:sort" in f:
        out.add("c:sort")
    if f & {"b:dict", "f:collections.Counter", "f:collections.defaultdict", "f:collections.OrderedDict"}:
        out.add("c:dict")
    if "b:set" in f or "b:frozenset" in f:
        out.add("c:set")
    if "b:max" in f or "b:min" in f:
        out.add("c:maxmin")
    return out


class _Normalizer(ast.NodeTransformer):
    """Erase local identifiers and literal values; keep builtins, imports, attributes."""

    def __init__(self, keep: set[str]):
        self.keep = keep
        self.names: dict[str, str] = {}

    def _n(self, x):
        if x in self.keep:
            return x
        return self.names.setdefault(x, f"v{len(self.names)}")

    def visit_Name(self, n):
        n.id = self._n(n.id)
        return n

    def visit_arg(self, n):
        n.arg = self._n(n.arg)
        n.annotation = None
        return n

    def visit_FunctionDef(self, n):
        n.name = self._n(n.name)
        n.returns = None
        if n.body and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant):
            n.body = n.body[1:] or [ast.Pass()]
        self.generic_visit(n)
        return n

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Constant(self, n):
        return ast.Constant(value=type(n.value).__name__)

    def visit_Expr(self, n):
        if isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            return None  # docstrings and bare strings
        self.generic_visit(n)
        return n


def describe(code: str) -> dict:
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return {"ast_hash": "unparsable:" + hashlib.md5(code.encode()).hexdigest()[:12],
                "features": [], "approach": []}
    w = _Walker()
    try:
        w.visit(tree)
    except RecursionError:
        pass
    feats = w.f | _derived(w.f)
    try:
        norm = _Normalizer(BUILTINS | set(w.aliases)).visit(tree)
        h = hashlib.md5(ast.dump(norm, annotate_fields=False).encode()).hexdigest()[:16]
    except RecursionError:
        h = "deep:" + hashlib.md5(re.sub(r"\s+", "", code).encode()).hexdigest()[:12]
    approach = sorted(x for x in feats if x not in BOILERPLATE)
    return {"ast_hash": h, "features": sorted(feats), "approach": approach}


# --------------------------------------------------------------------------- bans

# Approach features that can be forbidden in plain words. Compliance is checked by
# re-describing the output: the feature must be absent.
BANS = {
    "c:sort": "Do not sort: no sorted() and no .sort().",
    "c:recursion": "Do not use recursion.",
    "c:while": "Do not use while loops.",
    "c:for": "Do not use for loops.",
    "c:comprehension": "Do not use list, set or dict comprehensions or generator expressions.",
    "c:lambda": "Do not use lambda.",
    "c:dict": "Do not use dictionaries (no dict, Counter or defaultdict).",
    "c:set": "Do not use sets.",
    "c:maxmin": "Do not use the built-ins max() or min().",
    "c:slice_step": "Do not use slices with a step, such as [::-1].",
    "c:nested_loop": "Do not nest one loop inside another.",
    "b:sum": "Do not use the built-in sum().",
    "b:enumerate": "Do not use enumerate().",
    "b:zip": "Do not use zip().",
    "b:abs": "Do not use abs().",
    "b:pow": "Do not use the built-in pow().",
    "b:any": "Do not use any() or all().",
    "b:all": "Do not use any() or all().",
    "a:count": "Do not use the .count() method.",
    "a:join": "Do not use str.join().",
    "a:replace": "Do not use str.replace().",
    "a:index": "Do not use the .index() method.",
    "a:find": "Do not use str.find().",
    "m:itertools": "Do not import itertools.",
    "m:collections": "Do not import collections.",
    "m:math": "Do not import math.",
    "m:heapq": "Do not import heapq.",
    "m:bisect": "Do not import bisect.",
    "m:numpy": "Do not use numpy.",
    "m:functools": "Do not import functools.",
    "m:re": "Do not use regular expressions (the re module).",
    "m:fractions": "Do not import fractions.",
    "m:decimal": "Do not import decimal.",
    "m:datetime": "Do not import datetime.",
    "m:string": "Do not import the string module.",
}
_BAN_ALSO = {"b:any": {"b:all"}, "b:all": {"b:any"}}

# Plan v2 tiers. Approach-level bans (sorting, recursion, data structures, modules, calls) are
# the main result. Syntax-level bans are reported separately: swapping one loop form for
# another is a rewrite, not a different approach.
SYNTAX_BANS = {"c:for", "c:while", "c:comprehension", "c:lambda", "c:slice_step", "c:nested_loop"}
BAN_TIERS = ("approach", "syntax")


def ban_tier(feature: str) -> str:
    return "syntax" if feature in SYNTAX_BANS else "approach"


def violates(approach: set[str], feature: str) -> bool:
    return feature in approach or bool(_BAN_ALSO.get(feature, set()) & approach)


# --------------------------------------------------------------------------- SQL

_SQL_KEYWORDS = ["join", "left join", "group by", "order by", "limit", "having", "distinct", "case",
                 "union", "intersect", "except", "exists", " in (", "between", "like", "cast", "iif",
                 "with ", "over (", "count(", "sum(", "avg(", "max(", "min(", "substr", "strftime",
                 "round(", "is null", "is not null"]


def describe_sql(sql: str) -> dict:
    """Same three fields for a SQL query; uses sqlglot when installed."""
    try:
        import sqlglot
        from sqlglot import exp

        tree = sqlglot.parse_one(sql, read="sqlite")
        feats = {"c:" + type(n).__name__.lower() for n in tree.walk()
                 if not isinstance(n, (exp.Column, exp.Identifier, exp.Literal, exp.Table, exp.TableAlias, exp.Alias))}
        feats |= {"t:" + t.name.lower() for t in tree.find_all(exp.Table)}
        if tree.find(exp.Subquery) or len(list(tree.find_all(exp.Select))) > 1:
            feats.add("c:nested_select")
        norm = tree.transform(lambda n: exp.Literal.string("?") if isinstance(n, exp.Literal) else n)
        h = hashlib.md5(norm.sql(dialect="sqlite").lower().encode()).hexdigest()[:16]
    except Exception:
        s = " " + re.sub(r"\s+", " ", sql.lower()) + " "
        feats = {"c:" + k.strip(" (") for k in _SQL_KEYWORDS if k in s}
        if s.count("select") > 1:
            feats.add("c:nested_select")
        h = hashlib.md5(re.sub(r"'[^']*'|\b\d+(\.\d+)?\b", "?", s).encode()).hexdigest()[:16]
    feats.discard("c:select")
    return {"ast_hash": h, "features": sorted(feats), "approach": sorted(feats)}
