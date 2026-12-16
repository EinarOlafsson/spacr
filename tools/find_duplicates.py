"""Inventory duplicate functions/classes in spacr/ (read-only; later a CI guard).

Usage: python tools/find_duplicates.py [--root spacr] [--tests tests] [--out CSV]
Finds exact/near duplicates (normalised AST, MinHash+Jaccard), same-name copies and
docstring-similar copies, counts callers, and writes a cluster CSV.
"""
import argparse, ast, collections, csv, hashlib, re, sys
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
    return {hashlib.md5(" ".join(toks[i:i + k]).encode()).digest()[:8] for i in range(max(1, len(toks) - k + 1))}


def collect(root, base):
    items = []
    for p in sorted(Path(root).rglob("*.py")):
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except Exception as e:
            print("skip", p, e, file=sys.stderr)
            continue
        mod = ".".join(p.relative_to(base).with_suffix("").parts)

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="spacr")
    ap.add_argument("--tests", default="tests")
    ap.add_argument("--out", default="docs/notes/duplicate_functions_inventory.csv")
    ap.add_argument("--min-stmts", type=int, default=5)
    ap.add_argument("--jaccard", type=float, default=0.8)
    ap.add_argument("--doc-cos", type=float, default=0.75)
    a = ap.parse_args()
    items = collect(a.root, Path(a.root).parent)
    print("scanned", len(items))
    recs = []
    for mod, q, node in items:
        ns = nstmts(node)
        doc = ast.get_docstring(node) or ""
        exact = hashlib.md5(ast.dump(normalise(node, True)).encode()).hexdigest()
        nn = normalise(node, False)
        sh = shingles(tokens(nn)) if ns >= a.min_stmts else set()
        recs.append(dict(mod=mod, q=q, line=node.lineno, ns=ns, doc=doc, exact=exact, sh=sh,
                         cls=isinstance(node, ast.ClassDef), name=q.split(".")[-1]))
    uf = UF()
    kind = {}
    edges = collections.defaultdict(set)

    def link(i, j, k):
        uf.u(i, j)
        edges[i].add(k)
        edges[j].add(k)

    by = collections.defaultdict(list)
    for i, r in enumerate(recs):
        if r["ns"] >= a.min_stmts:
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
        h = np.array([int.from_bytes(s, "little") & (2**61 - 1) for s in r["sh"]], dtype=np.int64)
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
                A, B = recs[i]["sh"], recs[j]["sh"]
                if len(A & B) / len(A | B) >= a.jaccard:
                    if recs[i]["exact"] != recs[j]["exact"]:
                        link(i, j, "near")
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
