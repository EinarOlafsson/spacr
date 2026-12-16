"""Find every reference to a module-level name, so a merged duplicate leaves no caller behind.

Usage: python tools/find_callers.py spacr.align._ncc [spacr.utils._file_md5 ...]

A reference is any of: an import of the name from its module (absolute or
relative), an attribute read ``mod.name`` on a variable bound to the module,
a bare load of the name inside the module itself (unless the module imports
that name from elsewhere, as a module does once it calls the owner), a ``getattr``/``setattr``/
``monkeypatch.setattr``/``mock.patch`` naming it by string, or the dotted
string ``"spacr.mod.name"`` anywhere (settings, registries, docs). Python
files under spacr/, tools/, tests/, scripts/, services/ and the repository
root are parsed; notebooks under Notebooks/ are parsed cell by cell; text
files under docs/ (except the translations in docs/i18n; the API manifest in
docs/source/_static/i18n/api is searched) are searched for the dotted name.

:func:`find_references` is shared with tests/test_no_caller_of_a_removed_name.py.
"""
import argparse
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY_DIRS = ("spacr", "tools", "tests", "scripts", "services", "spacr_drivers")
DOC_SUFFIXES = {".rst", ".md", ".txt", ".json", ".html", ".py"}
PATCHERS = {"setattr", "getattr", "delattr"}


def _module_of(path):
    """Dotted module name of a repository file (a package keeps ``.__init__``)."""
    rel = path.relative_to(ROOT).with_suffix("")
    return ".".join(rel.parts)


def _resolve(current, node):
    """Absolute module named by an ImportFrom node in module ``current``."""
    if not node.level:
        return node.module or ""
    pkg = current.split(".")
    base = pkg[:len(pkg) - node.level]
    return ".".join(base + ([node.module] if node.module else []))


def _scan_tree(tree, current, targets, where, hits):
    """Collect references to ``targets`` ({(module, name)}) in one parsed tree."""
    modules = {m for m, _ in targets}
    names = {n for _, n in targets}
    bound = {}
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in modules:
                    bound[alias.asname or alias.name] = alias.name
                if alias.asname is None and "." in alias.name:
                    bound.setdefault(alias.name, alias.name)
        elif isinstance(node, ast.ImportFrom):
            src = _resolve(current, node)
            for alias in node.names:
                if (current, alias.asname or alias.name) in targets and (src, alias.name) not in targets:
                    imported.add(alias.asname or alias.name)
                if (src, alias.name) in targets:
                    hits.append((where, node.lineno, "import %s.%s" % (src, alias.name)))
                full = src + "." + alias.name if src else alias.name
                if full in modules:
                    bound[alias.asname or alias.name] = full
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in names:
            base = node.value
            dotted = []
            while isinstance(base, ast.Attribute):
                dotted.insert(0, base.attr)
                base = base.value
            if isinstance(base, ast.Name):
                dotted.insert(0, base.id)
                head = ".".join(dotted)
                mod = bound.get(head) or bound.get(dotted[0], None)
                if mod and len(dotted) > 1 and head not in bound:
                    mod = mod + "." + ".".join(dotted[1:])
                if (mod, node.attr) in targets:
                    hits.append((where, node.lineno, "attribute %s.%s" % (mod, node.attr)))
        elif isinstance(node, ast.Name) and (current, node.id) in targets:
            if isinstance(node.ctx, ast.Load) and node.id not in imported:
                hits.append((where, node.lineno, "name %s.%s" % (current, node.id)))
        elif isinstance(node, ast.Call) and len(node.args) >= 2:
            func = node.func
            fname = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            first, second = node.args[0], node.args[1]
            if fname in PATCHERS and isinstance(second, ast.Constant) and second.value in names:
                mod = None
                if isinstance(first, ast.Name):
                    mod = bound.get(first.id)
                elif isinstance(first, ast.Constant) and isinstance(first.value, str):
                    mod = first.value
                if (mod, second.value) in targets:
                    hits.append((where, node.lineno, "%s %s.%s" % (fname, mod, second.value)))
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            for mod, name in targets:
                if node.value == "%s.%s" % (mod, name) or node.value.startswith("%s.%s." % (mod, name)):
                    hits.append((where, node.lineno, "string %s.%s" % (mod, name)))


def _py_files():
    for d in PY_DIRS:
        base = ROOT / d
        if base.is_dir():
            for p in sorted(base.rglob("*.py")):
                yield p
    for p in sorted(ROOT.glob("*.py")):
        yield p


def find_references(targets, include_docs=True):
    """Every reference to the given (module, name) pairs.

    :param targets: iterable of ``(dotted_module, name)``.
    :param include_docs: also search docs/ text and Notebooks/.
    :returns: list of ``(path, line, kind)``, path relative to the repository.
    """
    targets = set(targets)
    wanted = {name for _, name in targets}
    hits = []
    for p in _py_files():
        if "application" in p.parts and p.suffix != ".py":
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if not any(name in text for name in wanted):
            continue
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError):
            continue
        _scan_tree(tree, _module_of(p), targets, str(p.relative_to(ROOT)), hits)
    if not include_docs:
        return hits
    for p in sorted((ROOT / "Notebooks").rglob("*.ipynb")):
        try:
            cells = json.loads(p.read_text(encoding="utf-8")).get("cells", [])
        except (ValueError, UnicodeDecodeError):
            continue
        if not any(name in json.dumps(cells) for name in wanted):
            continue
        for i, cell in enumerate(cells):
            if cell.get("cell_type") != "code":
                continue
            src = "".join(cell.get("source", []))
            src = "\n".join("" if ln.lstrip().startswith(("%", "!")) else ln for ln in src.splitlines())
            try:
                tree = ast.parse(src)
            except SyntaxError:
                continue
            _scan_tree(tree, "__notebook__", targets, "%s#cell%d" % (p.relative_to(ROOT), i), hits)
    dotted = ["%s.%s" % t for t in targets]
    for p in sorted((ROOT / "docs").rglob("*")):
        if not p.is_file() or p.relative_to(ROOT / "docs").parts[0] == "i18n" or p.suffix not in DOC_SUFFIXES:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for d in dotted:
            if d in text:
                for n, line in enumerate(text.splitlines(), 1):
                    if d in line:
                        hits.append((str(p.relative_to(ROOT)), n, "doc %s" % d))
    return hits


def main(argv=None):
    """Print the references of each dotted name given on the command line."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="+", help="dotted names such as spacr.align._ncc")
    a = ap.parse_args(argv)
    targets = [tuple(n.rsplit(".", 1)) for n in a.names]
    for path, line, kind in sorted(find_references(targets)):
        print("%s:%d: %s" % (path, line, kind))
    return 0


if __name__ == "__main__":
    sys.exit(main())
