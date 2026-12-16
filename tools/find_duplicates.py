"""Inventory duplicate functions/classes in spacr/ (read-only; later a CI guard).

Usage: python tools/find_duplicates.py [--root spacr] [--tests tests] [--out CSV]
Finds exact/near duplicates (normalised AST, MinHash+Jaccard), same-name copies and
docstring-similar copies, counts callers, and writes a cluster CSV.
"""
import argparse, ast, collections, csv, hashlib, re, sys, zlib
from pathlib import Path

import warnings

import numpy as np

warnings.filterwarnings("ignore")

OPS_HINT = re.compile(r"(ops_|ops\b|cpg_|measure|object|mask|store|image_store|cli|engine|periscope|funk)")
SKIP_NAMES = {"__init__", "main", "run", "__repr__", "__str__", "__enter__", "__exit__", "setUp", "tearDown",
              "__len__", "__getitem__", "__iter__", "__eq__", "__hash__", "closeEvent", "paintEvent"}


class Norm(ast.NodeTransformer):
    def __init__(self, keep_consts):
        self.keep = keep_consts
        self.map = {}

    def _n(self, name):
        return self.map.setdefault(name, "v%d" % len(self.map))

    def visit_arg(self, node):
        node.arg = self._n(node.arg)
        node.annotation = None
        return node

    def visit_Name(self, node):
        if node.id in self.map:
            node.id = self.map[node.id]
        elif isinstance(node.ctx, (ast.Store, ast.Del)):
            node.id = self._n(node.id)
        return node

    def visit_Constant(self, node):
        if not self.keep:
            node.value = type(node.value).__name__
        return node


def strip_doc(body):
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
            and isinstance(body[0].value.value, str):
        return body[1:]
    return body


def nstmts(node):
    return sum(isinstance(n, ast.stmt) for n in ast.walk(node)) - 1


def normalise(node, keep):
    import copy
    n = copy.deepcopy(node)
    n.decorator_list = []
    n.returns = None if hasattr(n, "returns") else None
    n.name = "F"
    n.body = strip_doc(n.body) or [ast.Pass()]
    for sub in ast.walk(n):
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and sub is not n:
            sub.body = strip_doc(sub.body) or [ast.Pass()]
    if isinstance(n, ast.ClassDef):
        n.bases = []
        n.keywords = []
    nm = Norm(keep)
    n = nm.visit(n)
    ast.fix_missing_locations(n)
    return n


def tokens(n):
    out = []
    for x in ast.walk(n):
        t = type(x).__name__
        if isinstance(x, ast.Attribute):
            t += ":" + x.attr
        elif isinstance(x, ast.Name) and not x.id.startswith("v"):
            t += ":" + x.id
        out.append(t)
    return out


def shingles(toks, k=5):
    """The set of k-token shingles of ``toks``, each as a stable 32-bit checksum."""
    return {zlib.crc32("\x00".join(toks[i:i + k]).encode()) for i in range(max(1, len(toks) - k + 1))}


def collect(root, base, counts=None):
    items = []
    for p in sorted(Path(root).rglob("*.py")):
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except Exception as e:
            print("skip", p, e, file=sys.stderr)
            continue
        mod = ".".join(p.relative_to(base).with_suffix("").parts)
        if counts is not None:
            counts.update(_statement_counts(tree))

        def walk(node, prefix):
            for ch in ast.iter_child_nodes(node):
                if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    q = prefix + ch.name
                    items.append((mod, q, ch))
                    if isinstance(ch, ast.ClassDef):
                        walk(ch, q + ".")
                    # nested functions are not inventoried separately
                elif isinstance(ch, (ast.If, ast.Try, ast.With, ast.For, ast.While)):
                    walk(ch, prefix)
        walk(tree, "")
    return items


def call_counts(dirs):
    c = collections.Counter()
    for d in dirs:
        for p in Path(d).rglob("*.py"):
            try:
                tree = ast.parse(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            for n in ast.walk(tree):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                    c[n.id] += 1
                elif isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load):
                    c[n.attr] += 1
    return c


def words(s):
    return re.findall(r"[a-z]{3,}", s.lower())


class UF:
    def __init__(s):
        s.p = {}

    def f(s, a):
        s.p.setdefault(a, a)
        while s.p[a] != a:
            s.p[a] = s.p[s.p[a]]
            a = s.p[a]
        return a

    def u(s, a, b):
        s.p[s.f(a)] = s.f(b)


_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_SKIP_FIELDS = frozenset(("ctx", "type_comment", "returns", "decorator_list", "annotation"))


def _flat(node, names, out, consts, top):
    """Append a normalised, copy-free serialisation of ``node`` to ``out``.

    The normal form of :func:`normalise` (renamed arguments and stored names,
    no docstrings, decorators, annotations, return types or top-level bases)
    without deep-copying the tree; copying every class with all its methods
    was most of the run time. Constant values go to ``consts`` in order, so
    ``out`` alone is the constants-blind form and ``out + consts`` the exact one.
    """
    out.append(type(node).__name__)
    if isinstance(node, ast.Name):
        ident = node.id
        if ident in names:
            out.append(names[ident])
        elif isinstance(node.ctx, (ast.Store, ast.Del)):
            out.append(names.setdefault(ident, "v%d" % len(names)))
        else:
            out.append(ident)
        return
    if isinstance(node, ast.arg):
        out.append(names.setdefault(node.arg, "v%d" % len(names)))
        return
    if isinstance(node, ast.Constant):
        out.append(type(node.value).__name__)
        consts.append(repr(node.value))
        return
    if isinstance(node, ast.Attribute):
        out.append(":" + node.attr)
    is_def = isinstance(node, _DEFS)
    for field in node._fields:
        if field in _SKIP_FIELDS:
            continue
        value = getattr(node, field, None)
        if is_def:
            if field == "name":
                out.append("F" if top else value)
                continue
            if field == "body":
                value = strip_doc(value) or [ast.Pass()]
            elif top and field in ("bases", "keywords"):
                continue
        if isinstance(value, list):
            out.append("[")
            for item in value:
                if isinstance(item, ast.AST):
                    _flat(item, names, out, consts, False)
                else:
                    out.append(repr(item))
            out.append("]")
        elif isinstance(value, ast.AST):
            _flat(value, names, out, consts, False)
        elif value is not None:
            out.append(repr(value))


_BLOCKS = ("body", "orelse", "finalbody", "handlers", "cases")


def _statement_counts(tree):
    """``{id(def node): statements inside it}`` for every definition, in one pass.

    Only statement lists are followed (expressions hold no statements), which
    is what makes this cheap enough to run over the whole package.
    """
    counts = {}

    def count(block):
        total = 0
        for node in block:
            inner = 0
            for field in _BLOCKS:
                children = getattr(node, field, None)
                if children:
                    inner += count(children)
            if isinstance(node, _DEFS):
                counts[id(node)] = inner
            total += inner + (1 if isinstance(node, ast.stmt) else 0)
        return total

    count(tree.body)
    return counts


def _fingerprint(node, cache):
    """``(loose tokens, constants)`` of one definition, memoised by node.

    A class is its own statements plus the fingerprints of the definitions in
    its body, so a method is serialised once, not again for every class that
    holds it.
    """
    key = id(node)
    if key in cache:
        return cache[key]
    if not isinstance(node, ast.ClassDef):
        loose, consts = [], []
        _flat(node, {}, loose, consts, True)
    else:
        loose, consts = ["ClassDef", "["], []
        names = {}
        for item in strip_doc(node.body) or [ast.Pass()]:
            if isinstance(item, _DEFS):
                inner, inner_consts = _fingerprint(item, cache)
                loose.extend(["def", item.name] + inner)
                consts.extend(inner_consts)
            else:
                _flat(item, names, loose, consts, False)
        loose.append("]")
    cache[key] = (loose, consts)
    return loose, consts


def records(root, min_stmts=5):
    """Parse every function and class under ``root`` into a comparable record.

    Definitions shorter than ``min_stmts`` statements are recorded without a
    fingerprint: neither the exact nor the near pass looks at them.

    :param root: the package folder, such as ``spacr``.
    :param min_stmts: the shortest body that is compared.
    :returns: one dict per definition: mod, q, line, ns, doc, exact, sh, cls, name.
    """
    recs = []
    counts = {}
    cache = {}
    for mod, q, node in collect(root, Path(root).parent, counts):
        ns = counts[id(node)]
        doc = ast.get_docstring(node) or ""
        exact, sh = None, set()
        if ns >= min_stmts:
            loose, consts = _fingerprint(node, cache)
            exact = hashlib.md5("\x00".join(loose + ["|"] + consts).encode()).hexdigest()
            sh = shingles([t for t in loose if t != "[" and t != "]"])
        recs.append(dict(mod=mod, q=q, line=node.lineno, ns=ns, doc=doc, exact=exact, sh=sh,
                         cls=isinstance(node, ast.ClassDef), name=q.split(".")[-1]))
    return recs


def _encloses(a, b):
    """True when one record is a class holding the other (never a copy of it)."""
    if a["mod"] != b["mod"]:
        return False
    return b["q"].startswith(a["q"] + ".") or a["q"].startswith(b["q"] + ".")


def link_exact_and_near(recs, link, min_stmts=5, jaccard=0.8):
    """Call ``link(i, j, kind)`` for every exact or near AST copy among ``recs``.

    Exact: the same normalised AST with constants kept. Near: MinHash buckets
    (fixed seed) then a shingle Jaccard of at least ``jaccard``.
    """
    by = collections.defaultdict(list)
    for i, r in enumerate(recs):
        if r["ns"] >= min_stmts:
            by[r["exact"]].append(i)
    for v in by.values():
        for j in v[1:]:
            link(v[0], j, "exact")
    rng = np.random.default_rng(0)
    P = rng.integers(1, 2**61 - 1, size=(32, 1), dtype=np.int64)
    buckets = collections.defaultdict(list)
    for i, r in enumerate(recs):
        if not r["sh"]:
            continue
        h = np.fromiter(r["sh"], dtype=np.int64, count=len(r["sh"]))
        with np.errstate(over="ignore"):
            sig = ((h[None, :] * P) % (2**61 - 1)).min(axis=1)
        for b in range(8):
            buckets[(b, tuple(sig[b * 4:(b + 1) * 4]))].append(i)
    seen = set()
    for v in buckets.values():
        if len(v) > 60:
            continue
        for x in range(len(v)):
            for y in range(x + 1, len(v)):
                i, j = v[x], v[y]
                if (i, j) in seen:
                    continue
                seen.add((i, j))
                if _encloses(recs[i], recs[j]):
                    continue
                A, B = recs[i]["sh"], recs[j]["sh"]
                if len(A & B) / len(A | B) >= jaccard:
                    if recs[i]["exact"] != recs[j]["exact"]:
                        link(i, j, "near")


def ast_clusters(root="spacr", min_stmts=5, jaccard=0.8):
    """Clusters of exact or near copies only (the fast mode the CI guard runs).

    :returns: a sorted list of clusters, each a sorted list of ``module:qualname``.
    """
    recs = records(root, min_stmts)
    uf = UF()
    linked = set()

    def link(i, j, _kind):
        uf.u(i, j)
        linked.update((i, j))

    link_exact_and_near(recs, link, min_stmts, jaccard)
    groups = collections.defaultdict(set)
    for i in linked:
        groups[uf.f(i)].add("%s:%s" % (recs[i]["mod"], recs[i]["q"]))
    return sorted(sorted(g) for g in groups.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="spacr")
    ap.add_argument("--tests", default="tests")
    ap.add_argument("--out", default="docs/notes/duplicate_functions_inventory.csv")
    ap.add_argument("--min-stmts", type=int, default=5)
    ap.add_argument("--jaccard", type=float, default=0.8)
    ap.add_argument("--doc-cos", type=float, default=0.75)
    ap.add_argument("--fast", action="store_true",
                    help="exact/near AST clusters only, printed one per line in allowlist form")
    a = ap.parse_args()
    if a.fast:
        for cluster in ast_clusters(a.root, a.min_stmts, a.jaccard):
            print(" | ".join(cluster))
        return
    recs = records(a.root, a.min_stmts)
    print("scanned", len(recs))
    uf = UF()
    edges = collections.defaultdict(set)

    def link(i, j, k):
        uf.u(i, j)
        edges[i].add(k)
        edges[j].add(k)

    link_exact_and_near(recs, link, a.min_stmts, a.jaccard)
    names = collections.defaultdict(list)
    for i, r in enumerate(recs):
        if r["name"] not in SKIP_NAMES and r["ns"] >= 3 and len(r["name"]) > 4:
            names[r["name"].lstrip("_")].append(i)
    for v in names.values():
        mods = {recs[i]["mod"] for i in v}
        if len(mods) > 1 and len(v) <= 12:
            for j in v[1:]:
                if recs[j]["mod"] != recs[v[0]]["mod"]:
                    link(v[0], j, "samename")
    di = [i for i, r in enumerate(recs) if len(words(r["doc"])) >= 8 and r["ns"] >= 3]
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        X = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform([recs[i]["doc"] for i in di])
        for s in range(0, len(di), 500):
            S = (X[s:s + 500] @ X.T).toarray()
            for r_, c_ in zip(*np.where(S >= a.doc_cos)):
                i, j = di[s + r_], di[c_]
                if i < j and recs[i]["mod"] != recs[j]["mod"]:
                    link(i, j, "doc")
    except ImportError:
        print("sklearn missing: docstring pass skipped", file=sys.stderr)
    cc = call_counts([a.root, a.tests])
    groups = collections.defaultdict(list)
    for i in edges:
        groups[uf.f(i)].append(i)
    rows = []
    for gi, (root_, mem) in enumerate(sorted(groups.items(), key=lambda kv: -len(kv[1])), 1):
        for i in sorted(mem):
            r = recs[i]
            rows.append(dict(cluster=gi, size=len(mem), kinds="+".join(sorted(edges[i])), module=r["mod"],
                             member=r["q"], line=r["line"], stmts=r["ns"], callers=max(0, cc[r["name"]] - 1),
                             ops=int(bool(OPS_HINT.search(r["mod"])))))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("clusters", len(groups), "members", len(rows), "->", a.out)


if __name__ == "__main__":
    main()
