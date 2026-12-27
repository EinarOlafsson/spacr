"""Mechanical correctness checks on docstrings.

Instruction 112. A docstring can be present, counted, extracted and
translated into eight languages and still be wrong about the code beside it,
and none of the existing guards would notice -- they check that prose EXISTS.
These check that it AGREES.

Instruction 306 adds the reverse guarantee over an explicit public-callable
boundary.  That boundary is derived from source and signatures, never from
which definitions already have docstrings or ``:param:`` fields.  Otherwise
deleting the prose being checked would make the checker report less debt.

The legacy Tk modules are excluded, the same four excluded from instruction
60's coverage scope, because they are not maintained.
"""
from __future__ import annotations

# 2026-09-22: measured public growth and the three object helpers are
# accounted separately in features/data/411_object_helpers_2026-09-22.json.
# The public callable inventory retains its top-level/class boundary;
# nested signatures and rendered documents are checked in the helper tests.

import ast
import fnmatch
import hashlib
import importlib.util
import inspect
import pathlib
import re
import sys
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache

import pytest

#: Sphinx ``:param name:`` up to the next field or the end.
PARAM_FIELD = re.compile(r":param\s+([*\w]+)\s*:(.*?)(?=\n\s*:|\Z)", re.S)

#: Sphinx instance-variable fields accepted only for generated constructors.
IVAR_FIELD = re.compile(
    r"(?m)^[ \t]*:ivar[ \t]+(\*{0,2}[A-Za-z_]\w*)[ \t]*:")

GENERATED_CONSTRUCTOR_CATEGORIES = frozenset({
    "dataclass_constructor",
    "namedtuple_constructor",
})

#: The source spellings Napoleon accepts as parameter sections in these docs.
_NUMPY_PARAMETER_SECTIONS = {"parameters", "other parameters"}
_GOOGLE_PARAMETER_SECTIONS = {
    "args",
    "arguments",
    "keyword args",
    "keyword arguments",
    # Napoleon accepts this Google-style colon form as an alias too. Ten
    # current required parameters use it, so omitting it would merely move the
    # same false-negative from ``Args:`` to ``Parameters:``.
    "parameters",
    "other parameters",
}
_NUMPY_SECTION_UNDERLINE = re.compile(
    r"^[=\-`:'\"~^_*+#<>]{2,}\s*$")
_SOURCE_PARAMETER_NAME = re.compile(r"^\*{0,2}[A-Za-z_]\w*$")

#: "Defaults to X" / "defaults to ``X``".
CLAIMED_DEFAULT = re.compile(r"[Dd]efaults?\s+to\s+``?([^`.,;)\s]+)``?")

#: The retired Tk front end. Not maintained; see instruction 60.
LEGACY_MODULES = {"gui.py", "gui_core.py", "gui_elements.py", "gui_utils.py"}

# These source trees are not Python API inputs.  This mirrors
# ``docs/source/conf.py:autoapi_ignore`` rather than allowing generated
# translation payloads and documentation asset generators to inflate the
# callable inventory.
# Kept in the same order and spelling as ``docs/source/conf.py``. AutoAPI
# applies these with ``fnmatch`` to the ordered path, not by asking whether
# the path happens to contain the same component names in any order.
AUTOAPI_IGNORE = (
    "*/tests/*",
    "*/qt/tutorial/*",
    "*/resources/*/_generators/*",
    "*/qt/i18n_catalogs/*",
)

# Explicit overrides for modules whose leading-underscore spelling or launch
# role defeats the default rule. ``spacr.__main__`` is present in rendered
# AutoAPI; the Qt launch module and tutorial target are CLI-only, while the
# v1/v2 bridge remains a compatibility surface rather than rendered prose.
MODULE_EXPOSURES = {
    "spacr._parascape": "autoapi",
    "spacr.__main__": "autoapi",
    "spacr.qt.__main__": "cli_only",
    "spacr.qt.tutorial.__main__": "cli_only",
    "spacr._v1_v2_bridge": "compatibility",
}
CLI_ONLY_SYMBOLS = {
    "spacr.qt.run_without_setup",
    "spacr.qt.tutorial.__main__.main",
}

# ``Exception`` exposes a variadic positional constructor, so a useful
# conceptual name cannot be recovered from its signature. This one class has
# a deliberately reviewed, one-argument public contract; other exception
# prose remains subject to the ordinary ghost check.
EXCEPTION_PARAMETER_ALIASES = {
    "spacr.regression_qc.PanelUnavailable": frozenset({"reason"}),
}


@dataclass(frozen=True)
class _PublicCallable:
    """One source-owned callable contract admitted by the API boundary."""

    symbol: str
    category: str
    parameters: frozenset[str]
    required_parameters: frozenset[str]
    docstring: str
    accepted_documented_parameters: frozenset[str]
    variant_count: int
    docless_variant_count: int
    constructor_prose_variant_count: int
    exposure: str = "autoapi"
    accepts_arbitrary_keywords: bool = False


def _posix_update_prepared_key_move(entries, docs=None):
    """Apply only the reviewed same-body move in the October 17 contract."""
    import json
    from pathlib import Path

    move = json.loads((Path(__file__).resolve().parent / "data/release_contracts"
        / "posix_online_update_prepared_api_key_move_2026-10-21.json").read_text(encoding="utf-8"))
    assert move == {
        "old_symbol": "spacr.install_cleanup._run_macos_online_update.prepared",
        "new_symbol": "spacr.install_cleanup._run_posix_online_update.prepared",
        "docstring": "Offer Restart only after the replacement passes its staged checks.",
        "docstring_sha256": "eb89780f273278e9222a1987ac553218309513fdef4c36821c415e26354e8d28",
    }
    old, new = move["old_symbol"], move["new_symbol"]
    assert hashlib.sha256(move["docstring"].encode("utf-8")).hexdigest() == move["docstring_sha256"]
    assert entries[old] == move["docstring"]
    assert new not in entries
    if docs is not None:
        assert old not in docs
        assert docs[new] == move["docstring"]
    renamed = dict(entries)
    renamed[new] = renamed.pop(old)
    assert len(renamed) == len(entries)
    assert renamed.keys() - entries.keys() == {new}
    assert entries.keys() - renamed.keys() == {old}
    return renamed


def _documented_functions():
    """``(path, node, docstring)`` for every function carrying ``:param:``."""
    root = pathlib.Path(__file__).resolve().parent.parent / "spacr"
    for path in sorted(root.rglob("*.py")):
        if path.name in LEGACY_MODULES:
            continue
        try:
            tree = ast.parse(path.read_text(errors="replace", encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            doc = ast.get_docstring(node)
            if doc and ":param" in doc:
                yield path, node, doc


def _module_name(root: pathlib.Path, path: pathlib.Path) -> str:
    relative = path.relative_to(root).with_suffix("")
    parts = list(relative.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(("spacr", *parts))


def _clean_doc(node: ast.AST) -> str:
    """Match the cleaned source body used by the documentation extractor."""
    value = ast.get_docstring(node, clean=False) or ""
    return inspect.cleandoc(value).strip()


def _autoapi_ignore_match(path: pathlib.Path) -> str | None:
    """First configured AutoAPI ignore pattern matching the ordered path."""
    text = str(path)
    return next(
        (pattern for pattern in AUTOAPI_IGNORE
         if fnmatch.fnmatch(text, pattern)),
        None,
    )


def _docs_autoapi_literal(name: str):
    """Read one literal AutoAPI setting without executing Sphinx config."""
    path = (
        pathlib.Path(__file__).resolve().parent.parent
        / "docs" / "source" / "conf.py"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else (
            [node.target] if isinstance(node, ast.AnnAssign) else []
        )
        if any(
            isinstance(target, ast.Name) and target.id == name
            for target in targets
        ):
            try:
                return ast.literal_eval(node.value)
            except (TypeError, ValueError, SyntaxError) as exc:
                raise AssertionError(
                    f"docs/source/conf.py:{name} is no longer static") from exc
    raise AssertionError(f"docs/source/conf.py has no {name}")


def _module_exposure(
    root: pathlib.Path, path: pathlib.Path, module: str,
) -> str | None:
    """Rendered, CLI-only, compatibility-only, or outside the boundary."""
    if path.name in LEGACY_MODULES:
        return None
    if module in MODULE_EXPOSURES:
        return MODULE_EXPOSURES[module]
    # Preserve component order while making the match independent of the
    # checkout's absolute prefix, as AutoAPI's own ordered fnmatch is.
    relative = path.relative_to(root.parent)
    if _autoapi_ignore_match(relative) is not None:
        return None
    module_parts = module.split(".")[1:]
    if any(part.startswith("_") for part in module_parts):
        return None
    return "autoapi"


def _module_scope_nodes(statements):
    """Definitions/assignments that execute in module scope, branch by branch.

    ``if``/``try``/``with``/``match`` do not introduce a Python scope. A
    plain ``tree.body`` scan therefore loses definitions selected by optional
    dependencies -- exactly the FlowView and fractal parser hole this closes.
    Functions and classes *do* introduce scopes and are yielded without
    descending into their implementation bodies.
    """
    for node in statements:
        yield node
        if isinstance(node, ast.If):
            yield from _module_scope_nodes(node.body)
            yield from _module_scope_nodes(node.orelse)
        elif isinstance(node, (ast.Try, getattr(ast, "TryStar", ast.Try))):
            yield from _module_scope_nodes(node.body)
            for handler in node.handlers:
                yield from _module_scope_nodes(handler.body)
            yield from _module_scope_nodes(node.orelse)
            yield from _module_scope_nodes(node.finalbody)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            yield from _module_scope_nodes(node.body)
        elif hasattr(ast, "Match") and isinstance(node, ast.Match):
            for case in node.cases:
                yield from _module_scope_nodes(case.body)


def _literal_export_names(node: ast.AST, current, path: pathlib.Path):
    """Evaluate one static sequence expression used to update ``__all__``."""
    if isinstance(node, ast.Name) and node.id == "__all__":
        if current is None:
            raise AssertionError(f"{path}: __all__ is read before assignment")
        return current
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _literal_export_names(node.left, current, path)
        right = _literal_export_names(node.right, current, path)
        return left + right
    try:
        value = ast.literal_eval(node)
    except (TypeError, ValueError, SyntaxError) as exc:
        raise AssertionError(
            f"{path}: unresolved dynamic __all__ expression at line "
            f"{getattr(node, 'lineno', '?')}"
        ) from exc
    if not isinstance(value, (list, tuple, set, frozenset)):
        raise AssertionError(f"{path}: __all__ update is not a name sequence")
    if not all(isinstance(name, str) for name in value):
        raise AssertionError(f"{path}: __all__ contains a non-string name")
    if isinstance(value, (set, frozenset)):
        value = sorted(value)
    return tuple(value)


def _all_references(node: ast.AST):
    """Yield module-scope ``__all__`` references without entering scopes."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                         ast.Lambda)):
        return
    if isinstance(node, ast.Name) and node.id == "__all__":
        yield node
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "__all__"
    ):
        yield node
    for child in ast.iter_child_nodes(node):
        yield from _all_references(child)


def _has_all_write(node: ast.AST) -> bool:
    """Whether a compound statement contains an attempted ``__all__`` write."""
    return any(
        isinstance(reference, ast.Attribute)
        or (
            isinstance(reference, ast.Name)
            and isinstance(reference.ctx, (ast.Store, ast.Del))
        )
        for reference in _all_references(node)
    )


def _apply_export_statements(statements, states, path: pathlib.Path):
    """Abstractly execute supported top-level ``__all__`` operations."""
    for node in statements:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Name) and target.id == "__all__"
                   for target in targets):
                if len(targets) != 1:
                    raise AssertionError(
                        f"{path}: aliased __all__ assignment is unresolved")
                states = {
                    _literal_export_names(node.value, state, path)
                    for state in states
                }
                continue
            if any(
                isinstance(target, (ast.Attribute, ast.Subscript))
                and "__all__" in ast.unparse(target)
                for target in targets
            ):
                raise AssertionError(
                    f"{path}: unsupported indirect __all__ assignment")
        elif (
            isinstance(node, ast.AugAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "__all__"
        ):
            if not isinstance(node.op, ast.Add):
                raise AssertionError(f"{path}: unsupported __all__ augmented op")
            states = {
                _literal_export_names(node.target, state, path)
                + _literal_export_names(node.value, state, path)
                for state in states
            }
            continue
        elif (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and isinstance(node.value.func.value, ast.Name)
            and node.value.func.value.id == "__all__"
        ):
            call = node.value
            method = call.func.attr
            if method not in {"append", "extend"} or len(call.args) != 1 \
                    or call.keywords:
                raise AssertionError(
                    f"{path}: unsupported dynamic __all__.{method} call")
            updated = set()
            for state in states:
                if state is None:
                    raise AssertionError(
                        f"{path}: __all__.{method} before assignment")
                if method == "append":
                    try:
                        name = ast.literal_eval(call.args[0])
                    except (TypeError, ValueError, SyntaxError) as exc:
                        raise AssertionError(
                            f"{path}: dynamic __all__.append value") from exc
                    if not isinstance(name, str):
                        raise AssertionError(
                            f"{path}: __all__.append requires a string")
                    updated.add(state + (name,))
                else:
                    updated.add(
                        state + _literal_export_names(call.args[0], state, path))
            states = updated
            continue

        if isinstance(node, ast.If):
            if any(_all_references(node.test)):
                raise AssertionError(
                    f"{path}: unresolved __all__ reference in a condition")
            try:
                decision = ast.literal_eval(node.test)
            except (TypeError, ValueError, SyntaxError):
                decision = None
            if isinstance(decision, bool):
                branch = node.body if decision else node.orelse
                states = _apply_export_statements(branch, states, path)
            else:
                yes = _apply_export_statements(node.body, set(states), path)
                no = _apply_export_statements(node.orelse, set(states), path)
                states = yes | no
        elif isinstance(node, (ast.Try, getattr(ast, "TryStar", ast.Try))):
            normal = _apply_export_statements(node.body, set(states), path)
            normal = _apply_export_statements(node.orelse, normal, path)
            possible = set(normal)
            for handler in node.handlers:
                possible |= _apply_export_statements(
                    handler.body, set(states), path)
            states = _apply_export_statements(node.finalbody, possible, path)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            states = _apply_export_statements(node.body, states, path)
        elif hasattr(ast, "Match") and isinstance(node, ast.Match):
            possible = set()
            for case in node.cases:
                possible |= _apply_export_statements(
                    case.body, set(states), path)
            states = possible or states
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)) \
                and _has_all_write(node):
            raise AssertionError(
                f"{path}: loop-dependent __all__ mutation is unresolved")
        elif any(_all_references(node)):
            raise AssertionError(
                f"{path}: unsupported __all__ operation at line "
                f"{getattr(node, 'lineno', '?')}")
    return states


def _static_exports(tree: ast.Module, path: pathlib.Path):
    """Union of every statically possible final ``__all__`` state."""
    states = _apply_export_statements(tree.body, {None}, path)
    if states == {None}:
        return None
    if None in states:
        raise AssertionError(
            f"{path}: __all__ exists on only some top-level paths")
    return frozenset(name for state in states for name in state)


def _decorator_name(node: ast.AST) -> str:
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _is_property_definition(node: ast.AST) -> bool:
    """Properties are attributes in AutoAPI, not callable method entries."""
    return any(
        _decorator_name(decorator)
        in {"property", "setter", "deleter", "cached_property"}
        for decorator in node.decorator_list
    )


def _literal_keyword(call: ast.AST, name: str):
    if not isinstance(call, ast.Call):
        return None
    for keyword in call.keywords:
        if keyword.arg != name:
            continue
        try:
            return ast.literal_eval(keyword.value)
        except (TypeError, ValueError, SyntaxError):
            return None
    return None


def _imported_names(
    tree: ast.Module, module: str, package_module: bool,
) -> dict[str, str]:
    """Map local import spellings to their absolute source symbols."""
    imported_names: dict[str, str] = {}
    package = module if package_module else module.rsplit(".", 1)[0]
    for node in _module_scope_nodes(tree.body):
        if isinstance(node, ast.Import):
            for imported in node.names:
                local = imported.asname or imported.name.split(".", 1)[0]
                imported_names[local] = imported.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".")
                keep = len(parts) - (node.level - 1)
                if keep < 1:
                    continue
                base = ".".join(parts[:keep])
                if node.module:
                    base = f"{base}.{node.module}"
            else:
                base = node.module or ""
            for imported in node.names:
                if imported.name == "*":
                    continue
                local = imported.asname or imported.name
                imported_names[local] = ".".join(
                    part for part in (base, imported.name) if part)
    return imported_names


def _factory_names(imports: dict[str, str], nodes=()):
    """Local aliases for dataclass fields and both NamedTuple factories."""
    dataclasses = {"dataclass"}
    fields = {"field"}
    named_tuples = {"NamedTuple", "namedtuple"}
    for local, target in imports.items():
        if target == "dataclasses.dataclass":
            dataclasses.add(local)
        elif target == "dataclasses.field":
            fields.add(local)
        elif target in {"typing.NamedTuple", "collections.namedtuple"}:
            named_tuples.add(local)
    # Preserve straightforward source aliases (including chains) without
    # executing the module. This covers ``TupleFactory = NamedTuple`` as well
    # as aliases declared directly in an import statement.
    changed = True
    while changed:
        changed = False
        for node in nodes:
            targets = node.targets if isinstance(node, ast.Assign) else (
                [node.target] if isinstance(node, ast.AnnAssign) else []
            )
            if len(targets) != 1 or not isinstance(targets[0], ast.Name):
                continue
            source = _decorator_name(node.value)
            target = targets[0].id
            for names in (dataclasses, fields, named_tuples):
                if source in names and target not in names:
                    names.add(target)
                    changed = True
    return dataclasses, fields, named_tuples


def _is_dataclass(
    node: ast.ClassDef, decorator_names: set[str],
) -> bool:
    return any(
        _decorator_name(decorator) in decorator_names
        or _decorator_name(decorator) == "dataclass"
        for decorator in node.decorator_list
    )


def _dataclass_generates_init(
    node: ast.ClassDef, decorator_names: set[str],
) -> bool:
    for decorator in node.decorator_list:
        if (
            _decorator_name(decorator) in decorator_names
            or _decorator_name(decorator) == "dataclass"
        ):
            return _literal_keyword(decorator, "init") is not False
    return False


def _expression_symbol(
    node: ast.AST, module: str, imports: dict[str, str],
) -> str:
    """Resolve a simple local/imported dotted expression without importing."""
    if isinstance(node, ast.Subscript):
        node = node.value
    if isinstance(node, ast.Name):
        return imports.get(node.id, f"{module}.{node.id}")
    if isinstance(node, ast.Attribute):
        parts = ast.unparse(node).split(".")
        head = imports.get(parts[0], f"{module}.{parts[0]}")
        return ".".join((head, *parts[1:]))
    return ""


def _is_named_tuple(
    node: ast.ClassDef, named_tuple_names: set[str],
) -> bool:
    return any(
        _decorator_name(base) in named_tuple_names
        or _decorator_name(base) == "NamedTuple"
        for base in node.bases
    )


def _node_parameters(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[frozenset[str], frozenset[str]]:
    """All and required signature names, excluding bound receivers."""
    args = node.args
    positional = list(args.posonlyargs) + list(args.args)
    names = {arg.arg for arg in positional}
    names.update(arg.arg for arg in args.kwonlyargs)
    if args.vararg:
        names.add(args.vararg.arg)
    if args.kwarg:
        names.add(args.kwarg.arg)

    required_positional = positional
    if args.defaults:
        required_positional = positional[:-len(args.defaults)]
    required = {arg.arg for arg in required_positional}
    required.update(
        arg.arg for arg, default in zip(args.kwonlyargs, args.kw_defaults)
        if default is None
    )
    return (
        frozenset(names - {"self", "cls"}),
        frozenset(required - {"self", "cls"}),
    )


def _local_generated_fields(
    node: ast.ClassDef, field_names: set[str], *, include_private: bool = False,
) -> dict[str, bool]:
    """Return local constructor fields, including private dataclass arguments."""
    fields: dict[str, bool] = {}
    for child in node.body:
        if not isinstance(child, ast.AnnAssign):
            continue
        if not isinstance(child.target, ast.Name):
            continue
        name = child.target.id
        annotation = ast.unparse(child.annotation)
        if (
            (name.startswith("_") and not include_private)
            or "ClassVar" in annotation
            or _decorator_name(child.annotation) == "KW_ONLY"
        ):
            continue

        field_call = (
            isinstance(child.value, ast.Call)
            and _decorator_name(child.value) in field_names
        )
        if field_call and _literal_keyword(child.value, "init") is False:
            continue

        required = False
        if child.value is None:
            required = True
        elif field_call:
            keywords = {keyword.arg for keyword in child.value.keywords}
            if "default" not in keywords and "default_factory" not in keywords:
                required = True
        fields[name] = required
    return fields


def _dataclass_constructor_parameters(
    symbol: str,
    node: ast.ClassDef,
    module_info: dict,
    class_index: dict[str, list[tuple[dict, ast.ClassDef]]],
    seen: frozenset[str] = frozenset(),
) -> tuple[frozenset[str], frozenset[str]]:
    """Resolve inherited dataclass fields once, then apply local overrides."""
    if symbol in seen:
        raise AssertionError(f"dataclass inheritance cycle at {symbol}")
    inherited: dict[str, bool] = {}
    next_seen = seen | {symbol}
    for base in node.bases:
        base_symbol = _expression_symbol(
            base, module_info["module"], module_info["imports"])
        possible_base_fields: dict[str, bool] = {}
        for base_info, base_node in class_index.get(base_symbol, []):
            if not _is_dataclass(base_node, base_info["dataclass_names"]):
                continue
            base_fields, base_required = _dataclass_constructor_parameters(
                base_symbol, base_node, base_info, class_index, next_seen)
            for name in base_fields:
                possible_base_fields[name] = (
                    possible_base_fields.get(name, False)
                    or name in base_required
                )
        inherited.update(possible_base_fields)
    inherited.update(_local_generated_fields(
        node, module_info["field_names"], include_private=True))
    return (
        frozenset(inherited),
        frozenset(name for name, required in inherited.items() if required),
    )


def _functional_namedtuple_parameters(
    node: ast.Assign | ast.AnnAssign,
    named_tuple_names: set[str],
) -> tuple[str, frozenset[str], frozenset[str]] | None:
    """Parse aliased functional ``NamedTuple``/``namedtuple`` declarations."""
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    if len(targets) != 1 or not isinstance(targets[0], ast.Name):
        return None
    call = node.value
    if not isinstance(call, ast.Call):
        return None
    if _decorator_name(call.func) not in named_tuple_names:
        return None

    names: list[str] = []
    if len(call.args) >= 2:
        fields = call.args[1]
        if isinstance(fields, ast.Constant) and isinstance(fields.value, str):
            names = fields.value.replace(",", " ").split()
        elif isinstance(fields, (ast.List, ast.Tuple)):
            for entry in fields.elts:
                if isinstance(entry, ast.Constant) \
                        and isinstance(entry.value, str):
                    names.append(entry.value)
                    continue
                if isinstance(entry, (ast.List, ast.Tuple)) and entry.elts:
                    first = entry.elts[0]
                    if isinstance(first, ast.Constant) \
                            and isinstance(first.value, str):
                        # The annotation is intentionally not literal-evaluated:
                        # ``str``, ``list[int]`` and imported types are all
                        # ordinary static NamedTuple declarations.
                        names.append(first.value)
                        continue
                raise AssertionError("dynamic functional NamedTuple field")
        else:
            raise AssertionError("dynamic functional NamedTuple fields")
    else:
        names = [
            keyword.arg for keyword in call.keywords
            if keyword.arg not in {"defaults", "module", "rename"}
        ]

    defaults = _literal_keyword(call, "defaults")
    optional = len(defaults) if isinstance(defaults, (list, tuple)) else 0
    required = names[:-optional] if optional else names
    return targets[0].id, frozenset(names), frozenset(required)


def _assignment_docstrings(statements) -> dict[int, str]:
    """PEP-258 prose following assignments, including conditional suites."""
    docs: dict[int, str] = {}
    for index, node in enumerate(statements):
        following = statements[index + 1] if index + 1 < len(statements) else None
        if (
            isinstance(node, (ast.Assign, ast.AnnAssign))
            and isinstance(following, ast.Expr)
            and isinstance(following.value, ast.Constant)
            and isinstance(following.value.value, str)
        ):
            docs[id(node)] = following.value.value.strip()
        if isinstance(node, ast.If):
            docs.update(_assignment_docstrings(node.body))
            docs.update(_assignment_docstrings(node.orelse))
        elif isinstance(node, (ast.Try, getattr(ast, "TryStar", ast.Try))):
            docs.update(_assignment_docstrings(node.body))
            for handler in node.handlers:
                docs.update(_assignment_docstrings(handler.body))
            docs.update(_assignment_docstrings(node.orelse))
            docs.update(_assignment_docstrings(node.finalbody))
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            docs.update(_assignment_docstrings(node.body))
        elif hasattr(ast, "Match") and isinstance(node, ast.Match):
            for case in node.cases:
                docs.update(_assignment_docstrings(case.body))
    return docs


def _literal_slots(node: ast.ClassDef) -> frozenset[str]:
    """Return a class's statically declared slot names."""
    names: set[str] = set()
    for child in node.body:
        targets = child.targets if isinstance(child, ast.Assign) else (
            [child.target] if isinstance(child, ast.AnnAssign) else []
        )
        if not any(
            isinstance(target, ast.Name) and target.id == "__slots__"
            for target in targets
        ):
            continue
        try:
            value = ast.literal_eval(child.value)
        except (TypeError, ValueError, SyntaxError) as exc:
            raise AssertionError(
                f"dynamic __slots__ on public class {node.name}") from exc
        if isinstance(value, str):
            value = (value,)
        if not isinstance(value, (list, tuple, set, frozenset)) \
                or not all(isinstance(name, str) for name in value):
            raise AssertionError(
                f"non-string __slots__ on public class {node.name}")
        names.update(value)
    return frozenset(names)


def _constructor_virtual_keywords(
    class_node: ast.ClassDef,
    constructor: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[frozenset[str], bool]:
    """Finite conceptual keywords consumed through an explicit ``**mapping``.

    A variadic keyword parameter is usually genuinely open and therefore
    cannot make a documented keyword a ghost. ``RoundResult`` is different:
    it consumes only keys named by a static ``__slots__`` declaration and
    silently ignores typos. Recognising that finite dispatch preserves its
    useful class-level ``:param:`` prose without granting an arbitrary-key
    loophole to every constructor that happens to spell ``**fields``.
    """
    if constructor.args.kwarg is None:
        return frozenset(), False
    mapping_name = constructor.args.kwarg.arg
    slots = _literal_slots(class_node)
    literal_keys: set[str] = set()
    dispatches_slots = False
    forwarded = False

    for child in ast.walk(constructor):
        if isinstance(child, ast.Call):
            for keyword in child.keywords:
                if (
                    keyword.arg is None
                    and isinstance(keyword.value, ast.Name)
                    and keyword.value.id == mapping_name
                ):
                    forwarded = True
            if (
                isinstance(child.func, ast.Attribute)
                and isinstance(child.func.value, ast.Name)
                and child.func.value.id == mapping_name
                and child.func.attr in {"get", "pop", "setdefault"}
                and child.args
            ):
                key = child.args[0]
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    literal_keys.add(key.value)
        elif (
            isinstance(child, ast.Subscript)
            and isinstance(child.value, ast.Name)
            and child.value.id == mapping_name
        ):
            key = child.slice
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                literal_keys.add(key.value)

    if slots:
        for loop in ast.walk(constructor):
            if not isinstance(loop, (ast.For, ast.AsyncFor)) \
                    or not isinstance(loop.target, ast.Name):
                continue
            iterator = ast.unparse(loop.iter)
            if iterator not in {"self.__slots__", "type(self).__slots__"}:
                continue
            loop_name = loop.target.id
            for child in ast.walk(ast.Module(body=loop.body, type_ignores=[])):
                if not isinstance(child, (ast.Call, ast.Subscript)):
                    continue
                if isinstance(child, ast.Call):
                    is_mapping_access = (
                        isinstance(child.func, ast.Attribute)
                        and isinstance(child.func.value, ast.Name)
                        and child.func.value.id == mapping_name
                        and child.func.attr in {"get", "pop", "setdefault"}
                        and child.args
                    )
                    key = child.args[0] if is_mapping_access else None
                else:
                    is_mapping_access = (
                        isinstance(child.value, ast.Name)
                        and child.value.id == mapping_name
                    )
                    key = child.slice if is_mapping_access else None
                if isinstance(key, ast.Name) and key.id == loop_name:
                    dispatches_slots = True

    finite = dispatches_slots and not forwarded
    accepted = literal_keys | (set(slots) if finite else set())
    return frozenset(accepted), not finite


_BUILTIN_EXCEPTION_NAMES = frozenset({
    "BaseException", "Exception", "ArithmeticError", "AssertionError",
    "AttributeError", "BufferError", "EOFError", "FloatingPointError",
    "GeneratorExit", "ImportError", "IndexError", "KeyError",
    "KeyboardInterrupt", "LookupError", "MemoryError", "NameError",
    "NotImplementedError", "OSError", "OverflowError", "ReferenceError",
    "RuntimeError", "StopAsyncIteration", "StopIteration", "SyntaxError",
    "SystemError", "SystemExit", "TypeError", "ValueError", "Warning",
    "ZeroDivisionError",
})


def _inherits_exception(
    symbol: str,
    node: ast.ClassDef,
    module_info: dict,
    class_index: dict[str, list[tuple[dict, ast.ClassDef]]],
    seen: frozenset[str] = frozenset(),
) -> bool:
    """Resolve a source-owned exception hierarchy without importing modules."""
    if symbol in seen:
        return False
    next_seen = seen | {symbol}
    for base in node.bases:
        tail = _decorator_name(base)
        if tail in _BUILTIN_EXCEPTION_NAMES:
            return True
        base_symbol = _expression_symbol(
            base, module_info["module"], module_info["imports"])
        for base_info, base_node in class_index.get(base_symbol, []):
            if _inherits_exception(
                base_symbol, base_node, base_info, class_index, next_seen,
            ):
                return True
        # External exception bases such as ``sqlite3.OperationalError`` are
        # not imported merely to ask their MRO. Their conventional terminal
        # spelling is the only static fact available and is narrower than
        # treating every unresolved imported class as an exception.
        if tail.endswith(("Error", "Exception")):
            return True
    return False


def _exception_constructor_parameters(
    symbol: str,
    node: ast.ClassDef,
    module_info: dict,
    class_index: dict[str, list[tuple[dict, ast.ClassDef]]],
    seen: frozenset[str] = frozenset(),
) -> tuple[frozenset[str], frozenset[str], frozenset[str], bool]:
    """Resolve the nearest inherited exception constructor statically."""
    if symbol in seen:
        return frozenset(), frozenset(), frozenset(), False
    next_seen = seen | {symbol}
    parameters: set[str] = set()
    required: set[str] = set()
    accepted: set[str] = set()
    arbitrary = False
    found_source_contract = False

    for base in node.bases:
        base_symbol = _expression_symbol(
            base, module_info["module"], module_info["imports"])
        for base_info, base_node in class_index.get(base_symbol, []):
            if not _inherits_exception(
                base_symbol, base_node, base_info, class_index, next_seen,
            ):
                continue
            constructors = [
                child for child in _module_scope_nodes(base_node.body)
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                and child.name == "__init__"
            ]
            if not constructors:
                constructors = [
                    child for child in _module_scope_nodes(base_node.body)
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and child.name == "__new__"
                ]
            if constructors:
                found_source_contract = True
                for constructor in constructors:
                    current, current_required = _node_parameters(constructor)
                    virtual, current_arbitrary = _constructor_virtual_keywords(
                        base_node, constructor)
                    parameters.update(current)
                    required.update(current_required)
                    accepted.update(current | virtual)
                    arbitrary |= current_arbitrary
            else:
                inherited = _exception_constructor_parameters(
                    base_symbol, base_node, base_info, class_index, next_seen)
                if inherited[0]:
                    found_source_contract = True
                    parameters.update(inherited[0])
                    required.update(inherited[1])
                    accepted.update(inherited[2])
                    arbitrary |= inherited[3]

    if not found_source_contract:
        # Built-in exception constructors accept an arbitrary positional
        # message/payload tuple, but not arbitrary keyword names.
        parameters.add("args")
        accepted.add("args")
    return (
        frozenset(parameters), frozenset(required), frozenset(accepted),
        arbitrary,
    )


_CATEGORY_PRIORITY = {
    "inherited_or_default_constructor": 0,
    "exception_constructor": 1,
    "namedtuple_constructor": 2,
    "dataclass_constructor": 3,
    "constructor": 4,
    "function": 5,
    "method": 5,
}


def _merge_callable(
    previous: _PublicCallable | None, current: _PublicCallable,
) -> _PublicCallable:
    """Merge alternate top-level branches into one runtime-union contract."""
    if previous is None:
        return current
    if previous.exposure != current.exposure:
        raise AssertionError(
            f"inconsistent exposure for {current.symbol}: "
            f"{previous.exposure} vs {current.exposure}")
    category = max(
        (previous.category, current.category),
        key=lambda value: _CATEGORY_PRIORITY[value],
    )
    docs = []
    for value in (previous.docstring, current.docstring):
        if value and value not in docs:
            docs.append(value)
    return _PublicCallable(
        symbol=current.symbol,
        category=category,
        parameters=previous.parameters | current.parameters,
        required_parameters=(
            previous.required_parameters | current.required_parameters),
        docstring="\n".join(docs),
        accepted_documented_parameters=(
            previous.accepted_documented_parameters
            | current.accepted_documented_parameters
        ),
        variant_count=previous.variant_count + current.variant_count,
        docless_variant_count=(
            previous.docless_variant_count + current.docless_variant_count),
        constructor_prose_variant_count=(
            previous.constructor_prose_variant_count
            + current.constructor_prose_variant_count),
        exposure=current.exposure,
        accepts_arbitrary_keywords=(
            previous.accepts_arbitrary_keywords
            or current.accepts_arbitrary_keywords
        ),
    )


def _source_module_infos(root: pathlib.Path) -> list[dict]:
    """Parse the admitted modules and their source-only visibility state."""
    infos: list[dict] = []
    for path in sorted(root.rglob("*.py")):
        module = _module_name(root, path)
        exposure = _module_exposure(root, path, module)
        if exposure is None:
            continue
        try:
            tree = ast.parse(path.read_text(errors="replace", encoding="utf-8"))
        except SyntaxError:
            continue
        imports = _imported_names(
            tree, module, package_module=path.name == "__init__.py")
        nodes = tuple(_module_scope_nodes(tree.body))
        dataclass_names, field_names, named_tuple_names = _factory_names(
            imports, nodes)
        infos.append({
            "path": path,
            "module": module,
            "exposure": exposure,
            "tree": tree,
            "nodes": nodes,
            "exports": _static_exports(tree, path),
            "imports": imports,
            "dataclass_names": dataclass_names,
            "field_names": field_names,
            "named_tuple_names": named_tuple_names,
            "assignment_docs": _assignment_docstrings(tree.body),
        })
    return infos


@lru_cache(maxsize=1)
def _public_callable_inventory() -> tuple[_PublicCallable, ...]:
    """Build the complete source-owned public callable boundary.

    A literal module ``__all__`` is authoritative; modules without one use
    Python's leading-underscore convention.  Public functions and direct
    methods of public top-level classes are admitted whether or not they have
    prose.  Nested functions and private members are implementation details.
    Properties are attribute contracts, and non-constructor dunders are not
    enabled in this project's AutoAPI configuration.

    Every admitted class contributes one constructor record.  An explicit
    ``__init__`` (or ``__new__`` fallback) owns its signature; dataclass and
    NamedTuple fields own generated signatures; other classes have no locally
    declared constructor parameters.  AutoAPI's ``class_content = 'both'``
    makes class and explicit-constructor prose one rendered contract, so both
    are searched for constructor fields.
    """
    root = pathlib.Path(__file__).resolve().parent.parent / "spacr"
    module_infos = _source_module_infos(root)
    class_index: dict[str, list[tuple[dict, ast.ClassDef]]] = {}
    for info in module_infos:
        for node in info["nodes"]:
            if isinstance(node, ast.ClassDef):
                class_index.setdefault(
                    f"{info['module']}.{node.name}", [],
                ).append((info, node))

    records: dict[str, _PublicCallable] = {}

    def admit(record: _PublicCallable) -> None:
        records[record.symbol] = _merge_callable(
            records.get(record.symbol), record)

    for info in module_infos:
        module = info["module"]
        exports = info["exports"]

        def visible(name: str, module=module, exports=exports) -> bool:
            symbol = f"{module}.{name}"
            if symbol in CLI_ONLY_SYMBOLS:
                return True
            if exports is not None:
                return name in exports
            return not name.startswith("_")

        for node in info["nodes"]:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                symbol = f"{module}.{node.name}"
                if not visible(node.name):
                    continue
                parameters, required = _node_parameters(node)
                doc = _clean_doc(node)
                exposure = (
                    "cli_only" if symbol in CLI_ONLY_SYMBOLS
                    else info["exposure"]
                )
                admit(_PublicCallable(
                    symbol=symbol,
                    category="function",
                    parameters=parameters,
                    required_parameters=required,
                    docstring=doc,
                    accepted_documented_parameters=parameters,
                    variant_count=1,
                    docless_variant_count=int(not doc),
                    constructor_prose_variant_count=0,
                    exposure=exposure,
                ))
                continue

            functional = None
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                functional = _functional_namedtuple_parameters(
                    node, info["named_tuple_names"])
            if functional is not None:
                name, parameters, required = functional
                if visible(name):
                    symbol = f"{module}.{name}"
                    doc = info["assignment_docs"].get(id(node), "")
                    admit(_PublicCallable(
                        symbol=symbol,
                        category="namedtuple_constructor",
                        parameters=parameters,
                        required_parameters=required,
                        docstring=doc,
                        accepted_documented_parameters=parameters,
                        variant_count=1,
                        docless_variant_count=int(not doc),
                        constructor_prose_variant_count=0,
                        exposure=info["exposure"],
                    ))
                continue

            if not isinstance(node, ast.ClassDef) or not visible(node.name):
                continue

            class_symbol = f"{module}.{node.name}"
            class_doc = _clean_doc(node)
            class_children = tuple(_module_scope_nodes(node.body))
            constructors = [
                child for child in class_children
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                and child.name == "__init__"
            ]
            if not constructors:
                constructors = [
                    child for child in class_children
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and child.name == "__new__"
                ]

            accepts_arbitrary_keywords = False
            constructor_prose_variant_count = 0
            accepted: frozenset[str]
            if constructors:
                parameter_names: set[str] = set()
                required_names: set[str] = set()
                accepted_names: set[str] = set()
                constructor_docs: list[str] = []
                for constructor in constructors:
                    parameters, required = _node_parameters(constructor)
                    virtual, arbitrary = _constructor_virtual_keywords(
                        node, constructor)
                    parameter_names.update(parameters)
                    required_names.update(required)
                    accepted_names.update(parameters | virtual)
                    accepts_arbitrary_keywords |= arbitrary
                    constructor_doc = _clean_doc(constructor)
                    if constructor_doc and constructor_doc not in constructor_docs:
                        constructor_docs.append(constructor_doc)
                if not constructor_docs:
                    for constructor in class_children:
                        if not isinstance(
                            constructor,
                            (ast.FunctionDef, ast.AsyncFunctionDef),
                        ) or constructor.name != "__new__":
                            continue
                        constructor_doc = _clean_doc(constructor)
                        if constructor_doc \
                                and constructor_doc not in constructor_docs:
                            constructor_docs.append(constructor_doc)
                parameters = frozenset(parameter_names)
                required = frozenset(required_names)
                accepted = frozenset(accepted_names)
                category = "constructor"
                constructor_prose_variant_count = len(constructor_docs)
                doc = class_doc
                for constructor_doc in constructor_docs:
                    # AutoAPI PythonClass.docstring uses one literal newline
                    # for class_content='both', including the empty-class case.
                    doc = f"{doc}\n{constructor_doc}"
            elif _dataclass_generates_init(node, info["dataclass_names"]):
                parameters, required = _dataclass_constructor_parameters(
                    class_symbol, node, info, class_index)
                accepted = parameters
                category = "dataclass_constructor"
                doc = class_doc
            elif _is_named_tuple(node, info["named_tuple_names"]):
                local_fields = _local_generated_fields(
                    node, info["field_names"])
                parameters = frozenset(local_fields)
                required = frozenset(
                    name for name, is_required in local_fields.items()
                    if is_required)
                accepted = parameters
                category = "namedtuple_constructor"
                doc = class_doc
            elif _inherits_exception(
                class_symbol, node, info, class_index,
            ):
                parameters, required, accepted, inherited_arbitrary = (
                    _exception_constructor_parameters(
                        class_symbol, node, info, class_index)
                )
                accepted |= EXCEPTION_PARAMETER_ALIASES.get(
                    class_symbol, frozenset())
                accepts_arbitrary_keywords |= inherited_arbitrary
                category = "exception_constructor"
                doc = class_doc
            else:
                parameters = required = accepted = frozenset()
                category = "inherited_or_default_constructor"
                doc = class_doc
            admit(_PublicCallable(
                symbol=class_symbol,
                category=category,
                parameters=parameters,
                required_parameters=required,
                docstring=doc,
                accepted_documented_parameters=accepted,
                variant_count=1,
                docless_variant_count=int(not doc),
                constructor_prose_variant_count=(
                    constructor_prose_variant_count),
                exposure=info["exposure"],
                accepts_arbitrary_keywords=accepts_arbitrary_keywords,
            ))

            for child in class_children:
                if not isinstance(
                    child, (ast.FunctionDef, ast.AsyncFunctionDef)
                ):
                    continue
                if child.name.startswith("_") or _is_property_definition(child):
                    continue
                parameters, required = _node_parameters(child)
                method_symbol = f"{class_symbol}.{child.name}"
                doc = _clean_doc(child)
                admit(_PublicCallable(
                    symbol=method_symbol,
                    category="method",
                    parameters=parameters,
                    required_parameters=required,
                    docstring=doc,
                    accepted_documented_parameters=parameters,
                    variant_count=1,
                    docless_variant_count=int(not doc),
                    constructor_prose_variant_count=0,
                    exposure=info["exposure"],
                ))

    return tuple(sorted(records.values(), key=lambda item: item.symbol))


def _public_callables():
    """Yield the cached immutable inventory to each independent ratchet."""
    yield from _public_callable_inventory()


def _real_parameters(node):
    args = node.args
    names = {a.arg for a in
             list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)}
    if args.vararg:
        names.add(args.vararg.arg)
    if args.kwarg:
        names.add(args.kwarg.arg)
    return names - {"self", "cls"}


def _required_parameters(node):
    """Parameters without a positional or keyword-only default."""
    args = node.args
    positional = list(args.posonlyargs) + list(args.args)
    if args.defaults:
        positional = positional[:-len(args.defaults)]
    names = {arg.arg for arg in positional}
    names.update(
        arg.arg for arg, default in zip(args.kwonlyargs, args.kw_defaults)
        if default is None
    )
    return names - {"self", "cls"}


def _declared_defaults(node):
    """``{name: literal}`` for parameters with a literal default."""
    args = node.args
    positional = [a.arg for a in list(args.posonlyargs) + list(args.args)]
    out = {}
    if args.defaults:
        for name, default in zip(positional[-len(args.defaults):],
                                 args.defaults):
            out[name] = default
    for name, default in zip(args.kwonlyargs, args.kw_defaults):
        if default is not None:
            out[name.arg] = default
    return out


def test_no_docstring_names_a_parameter_that_does_not_exist():
    """A ``:param`` for an argument that was renamed or removed.

    The most common way a docstring goes stale, and invisible to any check
    that only asks whether documentation is present.
    """
    ghosts = []
    checked = 0
    for path, node, doc in _documented_functions():
        checked += 1
        real = _real_parameters(node)
        documented = _documented_parameter_names(doc)
        missing = documented - real
        if missing:
            ghosts.append(
                f"{path.name}:{node.name} documents {sorted(missing)} "
                f"but takes {sorted(real)}")

    assert checked > 1000, (
        f"only {checked} documented functions found -- the sweep is not "
        "covering the package, so a green result proves nothing")
    assert not ghosts, "\n  ".join(ghosts)


def _sha256_lines(lines) -> str:
    return hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest()


def _line_indent(line: str) -> int:
    """Return the number of leading whitespace characters in ``line``."""
    return len(line) - len(line.lstrip())


def _section_field_names(line: str, *, google: bool) -> frozenset[str]:
    """Extract one valid source-style parameter field header.

    NumPy permits ``left, right : type`` and a name without a type. Google
    requires its field colon and permits ``name (type): description``. The
    identifier check is deliberately strict: prose, bullets and attribute
    fields must not become parameter documentation merely because they carry
    a colon.
    """
    before, colon, _after = line.strip().partition(":")
    if google:
        if not colon:
            return frozenset()
        typed = re.fullmatch(r"(.+?)\(\s*(.*\S)\s*\)\s*", before)
        if typed:
            before = typed.group(1).strip()

    raw_names = [name.strip() for name in before.split(",") if name.strip()]
    if not raw_names or any(
        _SOURCE_PARAMETER_NAME.fullmatch(name) is None
        for name in raw_names
    ):
        return frozenset()
    return frozenset(name.lstrip("*") for name in raw_names)


def _documented_parameter_names(docstring: str) -> frozenset[str]:
    """Names documented in source formats enabled by ``docs/source/conf.py``.

    This is intentionally source-only: the ordinary test environment does
    not install Sphinx. It mirrors the relevant Napoleon boundary without
    treating arbitrary prose as structured documentation:

    * native reST ``:param name:`` fields;
    * underlined NumPy ``Parameters`` / ``Other Parameters`` sections; and
    * indented Google ``Args:`` / argument / keyword aliases.

    NumPy ``Attributes`` and reST ``:ivar:`` describe object state, not call
    arguments. Markdown-looking ``Parameters:\n- name: ...`` also remains
    outside the boundary because Napoleon renders it as prose, not a parameter
    field.
    """
    documented = {
        name.lstrip("*") for name, _body in PARAM_FIELD.findall(docstring)
    }
    lines = docstring.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        heading = line.strip().lower()
        heading_indent = _line_indent(line)

        if (
            heading in _NUMPY_PARAMETER_SECTIONS
            and index + 1 < len(lines)
            and _NUMPY_SECTION_UNDERLINE.fullmatch(
                lines[index + 1].strip()) is not None
        ):
            field_index = index + 2
            while field_index < len(lines):
                field_line = lines[field_index]
                field_heading = field_line.strip().lower()
                if (
                    field_index + 1 < len(lines)
                    and _NUMPY_SECTION_UNDERLINE.fullmatch(
                        lines[field_index + 1].strip()) is not None
                ):
                    break
                if (
                    _line_indent(field_line) == heading_indent
                    and field_heading.endswith(":")
                    and field_heading[:-1] in _GOOGLE_PARAMETER_SECTIONS
                ):
                    break
                if field_line and _line_indent(field_line) < heading_indent:
                    break
                if (
                    not field_line
                    and field_index + 1 < len(lines)
                    and not lines[field_index + 1]
                ):
                    break
                if field_line and _line_indent(field_line) == heading_indent:
                    documented.update(
                        _section_field_names(field_line, google=False))
                field_index += 1
            index = field_index
            continue

        google_heading = (
            heading[:-1] if heading.endswith(":") else "")
        if google_heading in _GOOGLE_PARAMETER_SECTIONS:
            field_index = index + 1
            while field_index < len(lines) and not lines[field_index]:
                field_index += 1
            if (
                field_index < len(lines)
                and _line_indent(lines[field_index]) > heading_indent
            ):
                field_indent = _line_indent(lines[field_index])
                while field_index < len(lines):
                    field_line = lines[field_index]
                    if (
                        field_line
                        and _line_indent(field_line) <= heading_indent
                    ):
                        break
                    if (
                        field_line
                        and _line_indent(field_line) == field_indent
                    ):
                        documented.update(
                            _section_field_names(field_line, google=True))
                    field_index += 1
                index = field_index
                continue
        index += 1

    return frozenset(documented)


def _generated_constructor_ivar_names(
    item: _PublicCallable,
) -> frozenset[str]:
    """Required generated fields visibly described by exact ``:ivar:``."""
    if item.category not in GENERATED_CONSTRUCTOR_CATEGORIES:
        return frozenset()
    fields = {
        name.lstrip("*") for name in IVAR_FIELD.findall(item.docstring)
    }
    return frozenset(fields & item.required_parameters)


def _missing_required_parameters(item: _PublicCallable) -> frozenset[str]:
    """Required names absent from all callable-appropriate source prose."""
    documented = (
        _documented_parameter_names(item.docstring)
        | _generated_constructor_ivar_names(item)
    )
    return item.required_parameters - documented


def test_baseline_constructor_documents_every_field():
    """Baseline's optional failure reason is part of its public contract."""
    item = next(
        candidate for candidate in _public_callables()
        if candidate.symbol == "spacr.baseline.Baseline"
    )
    documented = _documented_parameter_names(item.docstring)
    assert item.parameters <= documented


@pytest.mark.parametrize("symbol", (
    "spacr.accelerator.Accelerator",
    "spacr.agreement.AgreementReport",
    "spacr.agreement.PairAgreement",
    "spacr.align.AlignResult",
    "spacr.align.PairResult",
    "spacr.align.Tile",
    "spacr.classify_classes.ClassRule",
    "spacr.classifier_quality.Confusion",
    "spacr.confusion.Confusion",
    "spacr.control_names.ControlSpec",
    "spacr.convert.ConversionResult",
    "spacr.convert.Mapping",
    "spacr.convert.SourceImage",
    "spacr.curation.LabelEdit",
    "spacr.custom_features.CustomFeature",
    "spacr.database_schema.Migration",
    "spacr.database_schema.MigrationReport",
    "spacr.feature_dict.ConditionalUnit",
    "spacr.feature_dict.FeatureEntry",
    "spacr.feature_dict.PropertyInfo",
    "spacr.figures.sheet.Sheet",
    "spacr.flowview.layout.GraphLayout",
    "spacr.external_masks.MaskMatch",
    "spacr.feature_dict.FeatureScope",
    "spacr.foreign.Conflict",
    "spacr.foreign.ColumnMap",
    "spacr.benchmark.Recommendation",
    "spacr.portable_paths.RerootReport",
    "spacr.figures.fast_render.RenderedPanel",
    "spacr.figures.scene.SceneReport",
    "spacr.selection.CategoryFilter",
    "spacr.selection.DataFilter",
    "spacr.selection.RangeFilter",
    "spacr.selection.Selection",
    "spacr.sra.RunFile",
    "spacr.api.MaskConfig",
    "spacr.api.MeasureConfig",
    "spacr.gene_measurement_sweep.SweepResult",
    "spacr.macro.Recording",
    "spacr.metadata_resolution.MetadataDecision",
    "spacr.metadata_resolution.MetadataRequest",
    "spacr.metadata_resolution.ResolutionResult",
    "spacr.measure_hooks.RegisteredHook",
    "spacr.measurement_scan.MeasurementEffect",
    "spacr.measurement_scan.ScanResult",
    "spacr.mixed_gpu.TorchMixedResults",
    "spacr.model_check.ModelReport",
    "spacr.multiple_testing.MethodSpec",
    "spacr.hyperparam.Trial",
    "spacr.schema.ColumnCollision",
    "spacr.schema.FieldID",
    "spacr.schema.ObjectID",
    "spacr.illumination.IlluminationField",
    "spacr.illumination.IlluminationModel",
    "spacr.illumination.PreparedIllumination",
    "spacr.flowview.events.NodeAdded",
    "spacr.flowview.events.EdgeAdded",
    "spacr.flowview.events.StageStarted",
    "spacr.flowview.events.StageProgress",
    "spacr.flowview.events.StageMetric",
    "spacr.flowview.events.StageThumbnail",
    "spacr.flowview.events.StageCompleted",
    "spacr.flowview.events.StageFailed",
    "spacr.plate_qc.GradientStats",
    "spacr.plate_qc.RingStats",
    "spacr.plate_measurements.PlateDatabase",
    "spacr.plate_measurements.PlateMerge",
    "spacr.plate_measurements.TableMerge",
    "spacr.plugins.ModelProviderContribution",
    "spacr.plugins.ReportSectionContribution",
    "spacr.report.Table",
    "spacr.report.Figure",
    "spacr.report.Report",
    "spacr.regex_infer.Proposal",
    "spacr.run_recommendations.Recommendation",
    "spacr.runctx.RunContext",
    "spacr.settings_advisor.Advice",
    "spacr.settings_advisor.Undecided",
    "spacr.updater.DryRun",
    "spacr.updater.InstallOffer",
    "spacr.updater.PackageChange",
    "spacr.updater.UpdateInfo",
    "spacr.umap_search.SearchRow",
    "spacr.umap_search.ClusterWalkRow",
    "spacr.curation.CurationEdit",
    "spacr.nonparametric_fits.Curve",
    "spacr.align.CanvasSpec",
    "spacr.attribution.Agreement",
    "spacr.attribution.Attribution",
    "spacr.batch_correction.BatchCorrectionReport",
    "spacr.lineage.LineageNode",
    "spacr.multi_database.MergeDecision",
    "spacr.multi_database.MergePlan",
    "spacr.multi_database.SourceSummary",
    "spacr.train_compare.TrainingRun",
    "spacr.train_compare.Comparison",
    "spacr.figures.stats.Assumption",
    "spacr.annotation_validation.Verdict",
    "spacr.confusion.ConfusionCell",
    "spacr.external_masks.ExternalMaskResult",
    "spacr.flowview.layout.NodeLayout",
    "spacr.crops.MigrationResult",
    "spacr.regex_infer.FieldEvidence",
    "spacr.attribution.MethodSpec",
    "spacr.external_masks.InputGroup",
    "spacr.foreign.MaskMapping",
    "spacr.foreign.ResolvedColumn",
    "spacr.nonparametric_fits.Agreement",
    "spacr.sudoku.SudokuResult",
    "spacr.train_compare.Series",
    "spacr.align.Placement",
    "spacr.report.Section",
    "spacr.figures.panels.Panel",
    "spacr.hit_attribution.HitRunContext",
    "spacr.power_model.ModelData",
    "spacr.predictions.MergeReport",
    "spacr.external_masks.ExternalMaskPlan",
    "spacr.annotation_validation.Screen",
    "spacr.hit_attribution.HitInvestigationResult",
))
def test_repaired_record_documents_every_constructor_parameter(symbol):
    """Each repaired generated record remains callable from its API prose."""
    item = next(
        candidate for candidate in _public_callables()
        if candidate.symbol == symbol
    )
    assert item.parameters <= _documented_parameter_names(item.docstring)


def _required_parameter_omission_inventory(
    items,
    canonical_aliases=frozenset(),
) -> tuple[list[str], Counter[str], Counter[str]]:
    """Exact omissions after narrow generated-field and alias handling."""
    omissions: list[str] = []
    omitted_callables: Counter[str] = Counter()
    omitted_parameters: Counter[str] = Counter()
    for item in items:
        if item.symbol in canonical_aliases:
            continue
        missing = _missing_required_parameters(item)
        if missing:
            omitted_callables[item.category] += 1
            omitted_parameters[item.category] += len(missing)
        omissions.extend(
            f"{item.symbol}:{name}" for name in missing)
    return omissions, omitted_callables, omitted_parameters


def _ghost_parameters(item: _PublicCallable) -> frozenset[str]:
    """Documented names that the callable's reviewed contract cannot take."""
    documented = _documented_parameter_names(item.docstring)
    if item.accepts_arbitrary_keywords:
        return frozenset()
    return documented - item.accepted_documented_parameters


@lru_cache(maxsize=1)
def _documentation_source_contract(
) -> tuple[dict[str, str], dict[str, str]]:
    """Load rendered prose and reviewed aliases without importing ``spacr``."""
    root = pathlib.Path(__file__).resolve().parent.parent
    tools = root / "tools"
    module_path = tools / "build_documentation_i18n.py"
    module_name = "_instruction306_documentation_builder"
    inserted_path = str(tools) not in sys.path
    if inserted_path:
        sys.path.insert(0, str(tools))
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    assert spec is not None and spec.loader is not None
    builder = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = builder
    try:
        spec.loader.exec_module(builder)
        return builder.public_docstrings(), dict(builder.API_DOC_ALIASES)
    finally:
        sys.modules.pop(module_name, None)
        if inserted_path:
            sys.path.remove(str(tools))


def _documentation_public_docstrings() -> dict[str, str]:
    """Exact source prose visible at each rendered AutoAPI boundary."""
    return _documentation_source_contract()[0]


def _documentation_api_doc_aliases() -> dict[str, str]:
    """Reviewed exact aliases used by the production documentation builder."""
    return _documentation_source_contract()[1]


def _callable_signature_contract(item: _PublicCallable):
    """All source-derived signature properties relevant to documentation."""
    return (
        item.category,
        item.exposure,
        item.parameters,
        item.required_parameters,
        item.accepted_documented_parameters,
        item.accepts_arbitrary_keywords,
    )


def _validated_callable_api_doc_aliases(
    items,
    rendered_docs: dict[str, str],
    aliases: dict[str, str],
) -> dict[str, str]:
    """Callable aliases with identical signatures and rendered prose."""
    by_symbol = {item.symbol: item for item in items}
    callable_aliases: dict[str, str] = {}
    for alias, canonical in aliases.items():
        assert canonical not in aliases, (
            f"API doc alias chain is not canonical: {alias} -> {canonical}"
        )
        assert alias in rendered_docs, f"API doc alias is not rendered: {alias}"
        assert canonical in rendered_docs, (
            f"API doc alias target is not rendered: {canonical}"
        )
        assert rendered_docs[alias], f"API doc alias has empty prose: {alias}"
        assert rendered_docs[alias] == rendered_docs[canonical], (
            f"API doc alias prose differs: {alias} -> {canonical}"
        )

        alias_item = by_symbol.get(alias)
        if alias_item is None:
            continue
        canonical_item = by_symbol.get(canonical)
        assert canonical_item is not None, (
            f"callable API doc alias target is absent: {alias} -> {canonical}"
        )
        assert _callable_signature_contract(alias_item) == (
            _callable_signature_contract(canonical_item)
        ), f"callable API doc alias signature differs: {alias} -> {canonical}"
        callable_aliases[alias] = canonical
    return callable_aliases


def _docstring_contract_differences(
    expected: dict[str, str], actual: dict[str, str],
) -> list[str]:
    """Hash-addressed missing or content-stale source documents."""
    differences: list[str] = []
    for symbol, expected_text in expected.items():
        expected_hash = hashlib.sha256(expected_text.encode()).hexdigest()
        if symbol not in actual:
            differences.append(f"{symbol}\0{expected_hash}\0MISSING")
            continue
        actual_hash = hashlib.sha256(actual[symbol].encode()).hexdigest()
        if actual[symbol] != expected_text:
            differences.append(
                f"{symbol}\0{expected_hash}\0{actual_hash}")
    return sorted(differences)


def test_public_boundary_helpers_reject_static_parser_evasions():
    """Exercise every state transition and fail-closed branch directly."""
    assert tuple(_docs_autoapi_literal("autoapi_ignore")) == AUTOAPI_IGNORE
    assert _docs_autoapi_literal("autoapi_options") == [
        "members", "show-inheritance", "show-module-summary",
    ]
    assert _docs_autoapi_literal("autoapi_python_class_content") == "both"

    path = pathlib.Path("synthetic_exports.py")
    tree = ast.parse("""
__all__ = ["discarded"]
__all__ = ("kept",)
__all__ += ["augmented"]
if OPTIONAL_DEPENDENCY:
    __all__.append("conditional_append")
else:
    __all__.extend(("conditional_extend",))
""")
    assert _static_exports(tree, path) == {
        "kept", "augmented", "conditional_append", "conditional_extend",
    }

    unresolved = (
        "__all__ = make_exports()",
        "__all__ = ['x']\nfor name in names:\n    __all__.append(name)",
        "__all__ = ['x']\nalias = __all__",
        "alias = __all__ = ['x']\nalias.append('y')",
        "__all__ = ['x']\n__all__.append(dynamic_name)",
    )
    for source in unresolved:
        try:
            _static_exports(ast.parse(source), path)
        except AssertionError:
            pass
        else:
            raise AssertionError(
                f"dynamic __all__ state was silently accepted: {source}")

    conditional = ast.parse("""
if OPTIONAL:
    def selected():
        pass
else:
    class Fallback:
        pass
try:
    def attempted():
        pass
except ImportError:
    def unavailable():
        pass
""")
    names = {
        node.name for node in _module_scope_nodes(conditional.body)
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }
    assert names == {"selected", "Fallback", "attempted", "unavailable"}

    # The AutoAPI patterns describe ordered paths. Merely containing the same
    # component names in a different order is not an exclusion.
    assert _autoapi_ignore_match(
        pathlib.Path("spacr/qt/tutorial/render.py"),
    ) == "*/qt/tutorial/*"
    assert _autoapi_ignore_match(
        pathlib.Path("spacr/tutorial/qt/render.py"),
    ) is None
    assert _autoapi_ignore_match(
        pathlib.Path("spacr/resources/icons/_generators/make.py"),
    ) == "*/resources/*/_generators/*"
    assert _autoapi_ignore_match(
        pathlib.Path("spacr/_generators/icons/resources/make.py"),
    ) is None


def test_generated_constructor_models_resist_signature_evasions():
    """Cover inherited dataclasses, exceptions and both tuple factories."""
    tree = ast.parse("""
from dataclasses import dataclass as record, field as value_field
from typing import NamedTuple as TypedTuple
from collections import namedtuple as tuple_factory

@record
class Base:
    name: str
    hidden: str = value_field(init=False)

@record
class Child(Base):
    count: int = 0
    _internal: bool = value_field(default=False, repr=False)
    _hidden: str = value_field(init=False)

class Failure(Exception):
    def __init__(self, reason: str):
        self.reason = reason

class SpecificFailure(Failure):
    pass

TupleAlias = TypedTuple
class Declared(TupleAlias):
    value: int

Typed = TypedTuple("Typed", [("key", str), ("payload", list[int])])
Plain = tuple_factory("Plain", "name count", defaults=(0,))
ViaAlias = TupleAlias("ViaAlias", [("value", int)])
""")
    imports = _imported_names(tree, "spacr.synthetic", package_module=False)
    nodes = tuple(_module_scope_nodes(tree.body))
    dataclass_names, field_names, named_tuple_names = _factory_names(
        imports, nodes)
    info = {
        "module": "spacr.synthetic",
        "imports": imports,
        "dataclass_names": dataclass_names,
        "field_names": field_names,
    }
    classes = {
        node.name: node for node in tree.body if isinstance(node, ast.ClassDef)
    }
    class_index = {
        f"spacr.synthetic.{name}": [(info, node)]
        for name, node in classes.items()
    }
    parameters, required = _dataclass_constructor_parameters(
        "spacr.synthetic.Child", classes["Child"], info, class_index)
    assert parameters == {"name", "count", "_internal"}
    assert required == {"name"}
    namespace = {"__name__": __name__}
    constructor_tree = ast.Module(
        body=[tree.body[0], classes["Base"], classes["Child"]], type_ignores=[])
    exec(compile(constructor_tree, "<dataclass-contract>", "exec", dont_inherit=True),
         namespace)
    actual_child = namespace["Child"]
    assert set(inspect.signature(actual_child).parameters) == parameters
    assert actual_child(name="accepted", _internal=True)._internal is True
    with pytest.raises(TypeError):
        actual_child(name="refused", _hidden="not a constructor argument")
    assert _inherits_exception(
        "spacr.synthetic.SpecificFailure", classes["SpecificFailure"],
        info, class_index,
    )
    exception_contract = _exception_constructor_parameters(
        "spacr.synthetic.SpecificFailure", classes["SpecificFailure"],
        info, class_index,
    )
    assert exception_contract == (
        frozenset({"reason"}), frozenset({"reason"}),
        frozenset({"reason"}), False,
    )
    assert _is_named_tuple(classes["Declared"], named_tuple_names)

    assignments = {
        node.targets[0].id: node for node in tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
    }
    typed = _functional_namedtuple_parameters(
        assignments["Typed"], named_tuple_names)
    plain = _functional_namedtuple_parameters(
        assignments["Plain"], named_tuple_names)
    via_alias = _functional_namedtuple_parameters(
        assignments["ViaAlias"], named_tuple_names)
    assert typed == (
        "Typed", frozenset({"key", "payload"}),
        frozenset({"key", "payload"}),
    )
    assert plain == (
        "Plain", frozenset({"name", "count"}), frozenset({"name"}),
    )
    assert via_alias == (
        "ViaAlias", frozenset({"value"}), frozenset({"value"}),
    )


def _validated_prior_live_settings_close_callables(callables):
    """Validate the hidden-dialog close contract before reproducing old pins."""
    import json
    fixture = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "43_hidden_live_preview_close_API_arrival_2026-10-08.json").read_text(encoding="utf-8"))
    assert fixture["schema"] == 1
    row = fixture["public_callable"]
    symbol = "spacr.qt.widgets.live_preview.LiveSettingsDialog.close"
    assert row["symbol"] == symbol
    assert fixture["API_arrivals"] == {symbol: row["docstring"]}
    expected = _PublicCallable(**dict(row,
        parameters=frozenset(row["parameters"]),
        required_parameters=frozenset(row["required_parameters"]),
        accepted_documented_parameters=frozenset(row["accepted_documented_parameters"])))
    actual = [item for item in callables if item.symbol == symbol]
    assert actual == [expected]
    assert expected.category == "method" and expected.exposure == "autoapi"
    assert not expected.parameters and not expected.required_parameters
    assert not expected.accepts_arbitrary_keywords
    return [item for item in callables if item.symbol != symbol]


def _validated_prior_home_ui_callables(callables, *, replay_dialog_signature=False):
    """Validate independent field feedback and paint arrivals before old pins."""
    callables = _validated_prior_live_settings_close_callables(callables)
    expected = {
        "spacr.qt.widgets.hint_bar.HintBar.setText": (
            "method", {"text"}, {"text"}),
        "spacr.qt.widgets.hint_bar.HintBar.showEvent": (
            "method", {"event"}, {"event"}),
        "spacr.qt.widgets.hint_bar.HintBar.text": (
            "method", set(), set()),
        "spacr.qt.widgets.ambient.AmbientWidget.set_field_effects": (
            "method", {"effects"}, {"effects"}),
        "spacr.qt.widgets.ambient.AmbientWidget.set_ripples_enabled": (
            "method", {"enabled"}, {"enabled"}),
        "spacr.qt.widgets.gate_editor.GateCanvas.paintEvent": (
            "method", {"event"}, {"event"}),
        "spacr.qt.widgets.hint_bar.HintBar.changeEvent": (
            "method", {"event"}, {"event"}),
    }
    by_symbol = {item.symbol: item for item in callables}
    for symbol, (category, parameters, required) in expected.items():
        item = by_symbol[symbol]
        assert item.category == category and item.exposure == "autoapi"
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.parameters == parameters and item.required_parameters == required
        assert item.accepted_documented_parameters == parameters
    field_symbol = "spacr.qt.widgets.ambient.field_ripple_for_widget"
    assert field_symbol not in by_symbol
    field_tree = ast.parse((pathlib.Path(__file__).resolve().parent.parent
                            / "spacr/qt/widgets/ambient.py").read_text(encoding="utf-8"))
    field_node = next(node for node in field_tree.body
                      if isinstance(node, ast.FunctionDef)
                      and node.name == "field_ripple_for_widget")
    field_parameters = {"widget", "edge", "rect", "strength"}
    assert _node_parameters(field_node) == (field_parameters, {"widget"})
    assert _documented_parameter_names(_clean_doc(field_node)) == field_parameters
    widget_symbol = "spacr.qt.widgets.ambient.AmbientWidget"
    widget = by_symbol[widget_symbol]
    assert widget.category == "constructor" and widget.exposure == "autoapi"
    assert "ripples_enabled" in widget.parameters
    assert "ripples_enabled" in widget.accepted_documented_parameters
    assert "ripples_enabled" not in widget.required_parameters
    assert "``None`` reads Preferences" in widget.docstring
    # 7af8b2c00 replaced closeEvent(event) with done(result) so every exit
    # releases controls. Validate that replacement before replaying old pins.
    dialog_symbol = "spacr.qt.widgets.live_preview.LiveSettingsDialog.done"
    dialog = by_symbol[dialog_symbol]
    assert dialog.category == "method" and dialog.exposure == "autoapi"
    assert dialog.variant_count == 1 and dialog.docless_variant_count == 0
    assert dialog.parameters == dialog.required_parameters == {"result"}
    assert dialog.accepted_documented_parameters == {"result"}
    assert "Restoring them in" in dialog.docstring
    assert "``done`` covers exits that do not deliver a close event." in dialog.docstring
    assert "spacr.qt.widgets.live_preview.LiveSettingsDialog.closeEvent" not in by_symbol
    callables = [replace(item,
                         symbol="spacr.qt.widgets.live_preview.LiveSettingsDialog.closeEvent",
                         parameters=frozenset({"event"}),
                         required_parameters=frozenset({"event"}),
                         accepted_documented_parameters=frozenset({"event"}))
                 if replay_dialog_signature and item.symbol == dialog_symbol
                 else item for item in callables]
    return [replace(item, parameters=item.parameters - {"ripples_enabled"},
                    accepted_documented_parameters=(
                        item.accepted_documented_parameters - {"ripples_enabled"}))
            if item.symbol == widget_symbol else item for item in callables
            if item.symbol not in expected]


def _validated_prior_worker_callables(callables, *, replay_dialog_signature=False):
    """Check the two queue preference arrivals before reproducing prior pins."""
    callables = _validated_prior_home_ui_callables(
        callables, replay_dialog_signature=replay_dialog_signature)
    expected = {
        "spacr.qt.preferences.get_database_write_queue_gib": set(),
        "spacr.qt.preferences.set_database_write_queue_gib": {"gib"},
    }
    by_symbol = {item.symbol: item for item in callables}
    for symbol, parameters in expected.items():
        item = by_symbol[symbol]
        assert item.category == "function" and item.exposure == "autoapi"
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.parameters == item.required_parameters == parameters
        assert item.accepted_documented_parameters == parameters
    return [item for item in callables if item.symbol not in expected]


def _validated_prior_scn_callables(callables):
    """Validate each new reader's full contract before reproducing old pins."""
    expected = {
        "spacr.convert.read_scn": ({"path", "index"}, {"path"}),
        "spacr.convert.scn_to_rgb8": ({"image", "meta"}, {"image", "meta"}),
        "spacr.qt.mask_engine.read_image": ({"path"}, {"path"}),
    }
    by_symbol = {item.symbol: item for item in callables}
    for symbol, (parameters, required) in expected.items():
        item = by_symbol[symbol]
        assert item.category == "function" and item.exposure == "autoapi"
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.parameters == parameters
        assert item.required_parameters == required
        assert item.accepted_documented_parameters == parameters
    return [item for item in callables if item.symbol not in expected]


def _validated_prior_radius_callables(callables):
    """Validate the exported radius, blink and popup-wave callable arrivals."""
    by_symbol = {item.symbol: item for item in callables}
    prefix = "spacr.qt.widgets.ambient.AmbientWidget"
    arrivals = {prefix + ".gravity_radius": set(),
                prefix + ".set_gravity_radius": {"value"},
                prefix + ".blink_percent": set(),
                prefix + ".popup_wave_frequency": set(),
                prefix + ".set_blink_percent": {"value"},
                prefix + ".set_popup_wave_frequency": {"value"}}
    for symbol, parameters in arrivals.items():
        item = by_symbol[symbol]
        assert item.category == "method" and item.exposure == "autoapi"
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.parameters == item.required_parameters == parameters
        assert item.accepted_documented_parameters == parameters
    widget = by_symbol[prefix]
    assert widget.category == "constructor" and widget.exposure == "autoapi"
    assert widget.parameters == {
        "parent", "theme", "palette", "background", "backdrop", "fps", "seed",
        "blur", "speed", "size", "resolution", "density", "direction",
        "corner_radius", "gravity_radius", "blink_percent", "popup_wave_frequency",
    }
    assert widget.required_parameters == set()
    assert widget.variant_count == 1 and widget.docless_variant_count == 0
    additions = {"gravity_radius", "blink_percent", "popup_wave_frequency"}
    assert additions <= widget.accepted_documented_parameters
    return [replace(item, parameters=item.parameters - additions,
                    accepted_documented_parameters=(
                        item.accepted_documented_parameters - additions))
            if item.symbol == prefix else item for item in callables
            if item.symbol not in arrivals]



def _validated_calibrated_batch_inventory(callables):
    """Bind prior Metal methods and current batch keywords before historical replay."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    sources = json.loads((root / "tests/data/release_contracts"
        / "538_718_calibrated_preview_and_metal_api_arrivals_2026-10-23.json").read_text(encoding="utf-8"))
    by_symbol = {item.symbol: item for item in callables}
    from tests.test_documentation_i18n import _current_718_metal_class_api
    current_sources = _current_718_metal_class_api(
        sources, {symbol: item.docstring for symbol, item in by_symbol.items()})
    constructor_symbols = {
        "spacr.mps_reduce.MetalKMeans", "spacr.mps_reduce.MetalPCA",
        "spacr.torch_loader.ArrayDataLoader",
    }
    for owner in constructor_symbols:
        module, class_name = owner.rsplit(".", 1)
        module_tree = ast.parse((root / (module.replace(".", "/") + ".py")).read_text(encoding="utf-8"))
        declaration = next(node for node in module_tree.body
                           if isinstance(node, ast.ClassDef) and node.name == class_name)
        constructor = next(node for node in declaration.body
                           if isinstance(node, ast.FunctionDef) and node.name == "__init__")
        assert _clean_doc(declaration) == sources[owner]
        assert current_sources[owner] == sources[owner] + "\n" + _clean_doc(constructor)
        assert by_symbol[owner].constructor_prose_variant_count == 1
        assert by_symbol[owner].docless_variant_count == 0
        assert by_symbol[owner].category == "constructor"
    tree = ast.parse((root / "spacr/mps_reduce.py").read_text(encoding="utf-8"))
    expected_methods = {
        "MetalPCA": {"fit": True, "transform": False,
                     "fit_transform": True, "inverse_transform": False},
        "MetalKMeans": {"fit": True, "predict": False,
                        "fit_predict": True, "fit_transform": True},
    }
    expected_docs = {'MetalPCA.fit': 'Fit PCA on CPU float64 data and select the projection backend.\n'
                     '\n'
                     ':param data: sample-by-feature matrix used to fit PCA.\n'
                     ':param y: ignored compatibility argument.\n'
                     ':returns: this fitted reducer.',
     'MetalPCA.transform': 'Project samples using the fitted CPU or Metal backend.\n'
                           '\n'
                           ':param data: sample-by-feature matrix with the fitted feature count.\n'
                           ':returns: NumPy array of projected samples, whitened when configured.',
     'MetalPCA.fit_transform': 'Fit PCA and project the same samples.\n'
                               '\n'
                               ':param data: sample-by-feature matrix used for fitting and '
                               'projection.\n'
                               ':param y: ignored compatibility argument.\n'
                               ':returns: NumPy array of projected samples, whitened when configured.',
     'MetalPCA.inverse_transform': 'Reconstruct feature values from fitted PCA coordinates.\n'
                                   '\n'
                                   ':param data: sample-by-component matrix of projected coordinates.\n'
                                   ':returns: NumPy array in the original feature space, undoing '
                                   'whitening when configured.',
     'MetalKMeans.fit': 'Fit cluster centers with chunked Metal assignment and updates.\n'
                        '\n'
                        ':param data: nonempty finite sample-by-feature matrix.\n'
                        ':param y: ignored compatibility argument.\n'
                        ':returns: this fitted clusterer.',
     'MetalKMeans.predict': 'Assign samples to the nearest fitted cluster centers on Metal.\n'
                            '\n'
                            ':param data: sample-by-feature matrix with the fitted feature count.\n'
                            ':returns: NumPy array of cluster indices.',
     'MetalKMeans.fit_predict': 'Fit cluster centers and return the training sample assignments.\n'
                                '\n'
                                ':param data: nonempty finite sample-by-feature matrix.\n'
                                ':param y: ignored compatibility argument.\n'
                                ':returns: NumPy array of training sample cluster indices.',
     'MetalKMeans.fit_transform': 'Fit cluster centers and compute distances to every center on '
                                  'Metal.\n'
                                  '\n'
                                  ':param data: nonempty finite sample-by-feature matrix.\n'
                                  ':param y: ignored compatibility argument.\n'
                                  ':returns: sample-by-cluster NumPy array of Euclidean distances.'}
    method_sources = json.loads((root / "tests/data/release_contracts"
        / "718_metal_reducer_method_api_arrivals_2026-10-24.json").read_text(encoding="utf-8"))
    assert method_sources == {"spacr.mps_reduce." + name: doc
                              for name, doc in expected_docs.items()}
    arrivals = set()
    for class_name, methods in expected_methods.items():
        owner = f"spacr.mps_reduce.{class_name}"
        assert by_symbol[owner].docstring == current_sources[owner]
        declaration = next(node for node in tree.body
                           if isinstance(node, ast.ClassDef) and node.name == class_name)
        assert _clean_doc(declaration) == sources[owner]
        public = {node.name: node for node in declaration.body
                  if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                  and not node.name.startswith("_")}
        assert public.keys() == methods.keys()
        for name, has_y in methods.items():
            symbol = owner + "." + name
            arrivals.add(symbol)
            item, node = by_symbol[symbol], public[name]
            parameters = {"data", "y"} if has_y else {"data"}
            assert item.parameters == item.accepted_documented_parameters == parameters
            assert item.required_parameters == {"data"}
            assert item.category == "method" and item.exposure == "autoapi"
            assert item.variant_count == 1 and item.docless_variant_count == 0
            assert item.constructor_prose_variant_count == 0
            assert not item.accepts_arbitrary_keywords
            assert item.docstring == _clean_doc(node) == expected_docs[class_name + "." + name]
            assert _documented_parameter_names(item.docstring) == parameters
            assert not node.decorator_list and not node.args.posonlyargs
            assert not node.args.vararg and not node.args.kwarg and not node.args.kwonlyargs
            assert [argument.arg for argument in node.args.args] == (
                ["self", "data", "y"] if has_y else ["self", "data"])
            assert all(argument.annotation is None for argument in node.args.args)
            assert len(node.args.defaults) == int(has_y)
            if has_y:
                assert ast.literal_eval(node.args.defaults[0]) is None
    assert len(arrivals) == 8 and not arrivals & sources.keys()
    iterator_symbol = "spacr.torch_loader.ArrayDataLoader.__iter__"
    iterator_sources = json.loads((root / "tests/data/release_contracts"
        / "718_metal_loader_iterator_api_arrival_2026-10-24.json").read_text(encoding="utf-8"))
    assert set(iterator_sources) == {iterator_symbol}
    assert iterator_symbol not in by_symbol
    loader_tree = ast.parse((root / "spacr/torch_loader.py").read_text(encoding="utf-8"))
    loader = next(node for node in loader_tree.body
                  if isinstance(node, ast.ClassDef) and node.name == "ArrayDataLoader")
    declaration = next(node for node in loader.body
                       if isinstance(node, ast.FunctionDef) and node.name == "__iter__")
    assert _clean_doc(declaration) == iterator_sources[iterator_symbol]
    assert [argument.arg for argument in declaration.args.args] == ["self"]
    assert not declaration.args.posonlyargs and not declaration.args.kwonlyargs
    assert not declaration.args.vararg and not declaration.args.kwarg and not declaration.args.defaults
    assert not declaration.decorator_list and declaration.returns is None
    assert not iterator_sources.keys() & (sources.keys() | arrivals)
    symbol = "spacr.pipeline_v2.stream_originals_to_stack"
    item = by_symbol[symbol]
    parameters = {"src", "mapper", "channels", "channel_names", "dst",
                  "metadata_root", "calibrated"}
    additions = {"metadata_root", "calibrated"}
    assert item.parameters == item.accepted_documented_parameters == parameters
    assert item.required_parameters == {"src", "mapper"}
    assert _documented_parameter_names(item.docstring) == parameters
    assert item.category == "function" and item.exposure == "autoapi"
    assert item.variant_count == 1
    assert item.docless_variant_count == item.constructor_prose_variant_count == 0
    assert not item.accepts_arbitrary_keywords
    tree = ast.parse((root / "spacr/pipeline_v2.py").read_text(encoding="utf-8"))
    declaration = next(node for node in tree.body
                       if isinstance(node, ast.FunctionDef)
                       and node.name == "stream_originals_to_stack")
    assert _clean_doc(declaration) == item.docstring
    assert not declaration.args.posonlyargs and not declaration.args.vararg and not declaration.args.kwarg
    assert [argument.arg for argument in declaration.args.args] == [
        "src", "mapper", "channels", "channel_names", "dst"]
    keywords = {argument.arg: argument for argument in declaration.args.kwonlyargs}
    assert keywords.keys() == additions
    assert ast.unparse(keywords["metadata_root"].annotation) == "Optional[Path]"
    assert ast.unparse(keywords["calibrated"].annotation) == "bool"
    defaults = _declared_defaults(declaration)
    assert ast.literal_eval(defaults["channels"]) == (0, 1, 2, 3)
    assert ast.literal_eval(defaults["channel_names"]) is None
    assert ast.literal_eval(defaults["dst"]) is None
    assert ast.literal_eval(defaults["metadata_root"]) is None
    assert ast.literal_eval(defaults["calibrated"]) is False
    fields = {match.group(1): " ".join(match.group(2).split())
              for match in PARAM_FIELD.finditer(item.docstring)}
    assert fields["metadata_root"] == "mapping CSV destination, defaulting to the source folder."
    assert fields["calibrated"] == (
        "preserve numeric planes and refuse missing, duplicate, "
        "non-2D or oversized channels for the separate calibrated route.")
    assert not additions & item.required_parameters
    callables = [replace(row, docstring=sources[row.symbol], constructor_prose_variant_count=0)
                 if row.symbol in constructor_symbols else row for row in callables]
    return [replace(row, parameters=row.parameters - additions,
                    accepted_documented_parameters=(row.accepted_documented_parameters - additions))
            if row.symbol == symbol else row for row in callables if row.symbol not in arrivals]


def _validated_prior_plaque_callables(callables):
    """Validate the optional diagnostics return before reproducing old pins."""
    symbol = "spacr.plaque.segment_plaque_image"
    item = next(item for item in callables if item.symbol == symbol)
    assert item.category == "function" and item.exposure == "autoapi"
    assert item.variant_count == 1 and item.docless_variant_count == 0
    assert item.parameters == {
        "image", "model", "settings", "return_flows", "return_metrics",
        "well_resize", "whole_frame"}
    assert item.required_parameters == {"image", "model", "settings"}
    assert item.accepted_documented_parameters == item.parameters
    assert {"return_metrics", "well_resize", "whole_frame"} <= _documented_parameter_names(
        item.docstring)
    figure_symbol = "spacr.plaque_papers.measure_figure_folder"
    figure = next(item for item in callables if item.symbol == figure_symbol)
    parameters = {
        "src", "dst", "detector", "segmenter", "imgsz", "confidence",
        "confirm_each", "plate_format", "pixels_per_um", "formation_hours",
        "growth_settings", "legends", "annotations", "read_text", "detect",
        "segment", "text_options", "min_size", "well_resize",
    }
    assert figure.parameters == figure.accepted_documented_parameters == parameters
    assert figure.required_parameters == {"src"}
    assert figure.category == "function" and figure.exposure == "autoapi"
    assert figure.variant_count == 1
    assert figure.docless_variant_count == figure.constructor_prose_variant_count == 0
    assert not figure.accepts_arbitrary_keywords
    assert _documented_parameter_names(figure.docstring) == parameters
    source = pathlib.Path(__file__).resolve().parents[1] / "spacr/plaque_papers.py"
    declaration = next(node for node in ast.parse(source.read_text(encoding="utf-8")).body
                       if isinstance(node, ast.FunctionDef)
                       and node.name == "measure_figure_folder")
    minimum = next(arg for arg in declaration.args.kwonlyargs if arg.arg == "min_size")
    assert ast.unparse(minimum.annotation) == "Optional[float]"
    assert ast.literal_eval(_declared_defaults(declaration)["min_size"]) is None
    minimum_doc = re.search(r":param min_size:(.*?)(?=\n\s*:returns:)",
                            figure.docstring, re.S)
    assert minimum_doc is not None
    assert " ".join(minimum_doc.group(1).split()) == (
        "minimum plaque area in square pixels of the input well crop, without "
        "rounding; 0 disables small-object removal. None leaves the segmenter's "
        "default unchanged. Ignored for a supplied ``segment``.")
    additions = {symbol: {"return_metrics", "well_resize", "whole_frame"},
                 figure_symbol: {"min_size", "well_resize"}}
    return [replace(item, parameters=item.parameters - additions[item.symbol],
                    accepted_documented_parameters=(
                        item.accepted_documented_parameters - additions[item.symbol]))
            if item.symbol in additions else item for item in callables]


def _validated_prior_701_callables(callables):
    """Check the three optional queue names before replaying unchanged pins."""
    import json
    fixture = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "701_make_masks_existing_api_changes_2026-10-13.json").read_text(encoding="utf-8"))
    assert fixture["schema"] == 1
    assert fixture["kind"] == "existing_callable_optional_parameter_changes"
    assert fixture["item"] == 701
    additions = {
        "spacr.curation_queue.build_queue": {"exclude_verdicts"},
        "spacr.curation_queue.CurationQueue": {
            "exclude_verdicts", "excluded_by_verdict"},
    }
    assert fixture["changes"].keys() == additions.keys()
    by_symbol = {item.symbol: item for item in callables}
    for symbol, names in additions.items():
        change = fixture["changes"][symbol]
        assert set(change["added_optional_parameters"]) == names
        item = by_symbol[symbol]
        actual = {
            key: sorted(value) if isinstance(value, frozenset) else value
            for key, value in vars(item).items() if key != "docstring"
        }
        assert actual == change["after"], symbol
        assert not names & item.required_parameters
        documented = (set(IVAR_FIELD.findall(item.docstring))
                      if item.category in GENERATED_CONSTRUCTOR_CATEGORIES
                      else _documented_parameter_names(item.docstring))
        assert names <= documented, symbol
        prior = replace(item, parameters=item.parameters - names,
                        accepted_documented_parameters=(
                            item.accepted_documented_parameters - names))
        prior_row = {
            key: sorted(value) if isinstance(value, frozenset) else value
            for key, value in vars(prior).items() if key != "docstring"
        }
        assert prior_row == change["before"], symbol
    return [replace(item, parameters=item.parameters - additions[item.symbol],
                    accepted_documented_parameters=(
                        item.accepted_documented_parameters - additions[item.symbol]))
            if item.symbol in additions else item for item in callables]


def _validated_prior_152_callables(callables):
    """Validate round_features' optional channel and family selection.

    Issue #152 (2026-10-18) lets a Suggest round choose its feature classes;
    the two keyword-only parameters are checked here, then the historical
    row is replayed so every older pin below is unchanged.
    """
    import json
    root = pathlib.Path(__file__).resolve().parents[1]
    fixture = json.loads((root / "tests/data/release_contracts"
        / "152_round_features_api_changes_2026-10-18.json").read_text(encoding="utf-8"))
    assert fixture["schema"] == 1
    assert fixture["kind"] == "existing_callable_optional_parameter_changes"
    assert fixture["item"] == "issue-152"
    symbol = "spacr.active_learning.round_features"
    assert set(fixture["changes"]) == {symbol}
    change = fixture["changes"][symbol]
    added = set(change["added_optional_parameters"])
    assert added == {"channels", "families"}
    item = next(item for item in callables if item.symbol == symbol)
    actual = {
        key: sorted(value) if isinstance(value, frozenset) else value
        for key, value in vars(item).items() if key != "docstring"
    }
    assert actual == change["after"]
    assert not added & item.required_parameters
    assert added <= _documented_parameter_names(item.docstring)
    tree = ast.parse((root / "spacr/active_learning.py").read_text(encoding="utf-8"))
    declaration = next(node for node in tree.body
                       if isinstance(node, ast.FunctionDef)
                       and node.name == "round_features")
    assert [arg.arg for arg in declaration.args.kwonlyargs] == [
        "channels", "families"]
    assert all(isinstance(d, ast.Constant) and d.value is None
               for d in declaration.args.kw_defaults)
    prior = replace(item, parameters=item.parameters - added,
                    accepted_documented_parameters=(
                        item.accepted_documented_parameters - added))
    prior_row = {
        key: sorted(value) if isinstance(value, frozenset) else value
        for key, value in vars(prior).items() if key != "docstring"
    }
    assert prior_row == change["before"]
    return [prior if item.symbol == symbol else item for item in callables]


def _validated_prior_708_callables(callables):
    """Validate the optional embedded-lineage input before replaying old pins."""
    import json
    root = pathlib.Path(__file__).resolve().parents[1]
    fixture = json.loads((root / "tests/data/release_contracts"
        / "708_label_time_existing_api_changes_2026-10-16.json").read_text(encoding="utf-8"))
    assert fixture["schema"] == 1
    assert fixture["kind"] == "existing_callable_optional_parameter_changes"
    assert fixture["item"] == 708
    symbol = "spacr.qt.mask_engine.save_mask"
    assert set(fixture["changes"]) == {symbol}
    change = fixture["changes"][symbol]
    assert change["added_optional_parameters"] == ["lineage"]
    item = next(item for item in callables if item.symbol == symbol)
    actual = {
        key: sorted(value) if isinstance(value, frozenset) else value
        for key, value in vars(item).items() if key != "docstring"
    }
    assert actual == change["after"]
    assert "lineage" not in item.required_parameters
    assert "lineage" in _documented_parameter_names(item.docstring)
    tree = ast.parse((root / "spacr/qt/mask_engine.py").read_text(encoding="utf-8"))
    declaration = next(node for node in tree.body
                       if isinstance(node, ast.FunctionDef)
                       and node.name == "save_mask")
    assert [arg.arg for arg in declaration.args.kwonlyargs] == [
        "preserve_ids", "lineage"]
    default = declaration.args.kw_defaults[-1]
    assert isinstance(default, ast.Constant) and default.value is None
    prior = replace(item, parameters=item.parameters - {"lineage"},
                    accepted_documented_parameters=(
                        item.accepted_documented_parameters - {"lineage"}))
    prior_row = {
        key: sorted(value) if isinstance(value, frozenset) else value
        for key, value in vars(prior).items() if key != "docstring"
    }
    assert prior_row == change["before"]
    return [prior if item.symbol == symbol else item for item in callables]


def _validated_prior_699_callables(callables):
    """Bind current remote constructors before replaying the older SSH boundary."""
    profile = next(item for item in callables
                   if item.symbol == "spacr.remote_execution.ExecutionProfile")
    tree = ast.parse((pathlib.Path(__file__).resolve().parents[1]
                      / "spacr/remote_execution.py").read_text(encoding="utf-8"))
    declaration = next(node for node in tree.body
                       if isinstance(node, ast.ClassDef)
                       and node.name == "ExecutionProfile")
    fields = {
        node.target.id: (ast.unparse(node.annotation),
                         ast.unparse(node.value) if node.value is not None else None)
        for node in declaration.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    }
    expected_fields = {
        **{name: ("str", "''") for name in (
            "host", "workdir", "local_root", "remote_root", "scheduler_options",
            "submit_command", "status_command", "cancel_command", "log_command",
            "job_id_pattern")},
        "name": ("str", None), "backend": ("str", None),
        "runner": ("str", "'spacr-run'"), "poll_seconds": ("int", "10"),
        "ssh_options": ("Dict[str, str]", "field(default_factory=dict)"),
        "ssh_interactive": ("bool", "False"),
        "ssh_keychain": ("bool", "False"),
    }
    remote_additions = {
        **{name: ("str", "''") for name in (
            "auth_mode", "ssh_command", "env_setup", "job_script", "login_hosts")},
        "resources": ("Dict[str, str]", "field(default_factory=dict)"),
        "direct_run": ("bool", "False"),
    }
    assert len(expected_fields) == 17 and len(remote_additions) == 7
    assert not expected_fields.keys() & remote_additions.keys()
    assert fields == expected_fields | remote_additions
    assert [ast.unparse(node) for node in declaration.decorator_list] == ["dataclass(frozen=True)"]
    assert profile.category == "dataclass_constructor"
    assert profile.exposure == "autoapi"
    assert profile.parameters == expected_fields.keys() | remote_additions.keys()
    assert profile.required_parameters == {"name", "backend"}
    assert profile.accepted_documented_parameters == profile.parameters
    assert _documented_parameter_names(profile.docstring) == profile.parameters
    assert profile.variant_count == 1
    assert profile.docless_variant_count == profile.constructor_prose_variant_count == 0
    assert not profile.accepts_arbitrary_keywords
    additions = {"ssh_options", "ssh_interactive", "ssh_keychain"} | remote_additions.keys()
    assert not additions & profile.required_parameters
    prior = replace(profile, parameters=profile.parameters - additions,
                    accepted_documented_parameters=(
                        profile.accepted_documented_parameters - additions))
    assert prior.parameters == expected_fields.keys() - {
        "ssh_options", "ssh_interactive", "ssh_keychain"}
    job = next(item for item in callables if item.symbol == "spacr.remote_execution.RemoteJob")
    job_declaration = next(node for node in tree.body
                           if isinstance(node, ast.ClassDef) and node.name == "RemoteJob")
    job_fields = {
        node.target.id: (ast.unparse(node.annotation),
                         ast.unparse(node.value) if node.value is not None else None)
        for node in job_declaration.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    }
    expected_job_fields = {
        **{name: ("str", None) for name in ("job_id", "module", "profile_name", "backend")},
        **{name: ("str", "''") for name in (
            "external_id", "settings_path", "settings_sha256", "remote_settings_path",
            "remote_job_dir", "log_reference", "log_tail", "error")},
        "status": ("str", "'submitting'"),
        "created_utc": ("str", "field(default_factory=_utc_now)"),
        "updated_utc": ("str", "field(default_factory=_utc_now)"),
        "exit_code": ("Optional[int]", "None"),
        "profile": ("Dict[str, Any]", "field(default_factory=dict)"),
    }
    job_additions = {name: ("str", "''") for name in ("job_script", "allocation_id")}
    assert len(expected_job_fields) == 17 and len(job_additions) == 2
    assert job_fields == expected_job_fields | job_additions
    assert [ast.unparse(node) for node in job_declaration.decorator_list] == ["dataclass"]
    assert job.category == "dataclass_constructor" and job.exposure == "autoapi"
    assert job.parameters == job.accepted_documented_parameters == job_fields.keys()
    assert job.required_parameters == {"job_id", "module", "profile_name", "backend"}
    assert _documented_parameter_names(job.docstring) == job.parameters
    assert job.variant_count == 1
    assert job.docless_variant_count == job.constructor_prose_variant_count == 0
    assert not job.accepts_arbitrary_keywords
    assert not job_additions.keys() & job.required_parameters
    prior_job = replace(job, parameters=job.parameters - job_additions.keys(),
                        accepted_documented_parameters=(
                            job.accepted_documented_parameters - job_additions.keys()))
    assert prior_job.parameters == expected_job_fields.keys()
    screen = next(item for item in callables
                  if item.symbol == "spacr.qt.screens.distributed_jobs.DistributedJobsScreen")
    screen_tree = ast.parse((pathlib.Path(__file__).resolve().parents[1]
                            / "spacr/qt/screens/distributed_jobs.py").read_text(encoding="utf-8"))
    screen_declaration = next(node for node in screen_tree.body
                              if isinstance(node, ast.ClassDef) and node.name == "DistributedJobsScreen")
    constructor = next(node for node in screen_declaration.body
                       if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    assert [argument.arg for argument in constructor.args.args] == ["self", "parent"]
    assert all(argument.annotation is None for argument in constructor.args.args)
    assert [ast.unparse(value) for value in constructor.args.defaults] == ["None"]
    assert not constructor.args.posonlyargs and not constructor.args.vararg and not constructor.args.kwarg
    assert [(argument.arg, ast.unparse(argument.annotation)) for argument in constructor.args.kwonlyargs] == [
        ("manager", "Optional[RemoteJobManager]"), ("threaded", "bool"),
        ("auto_poll", "bool"), ("preview", "Optional[bool]")]
    assert [ast.unparse(value) for value in constructor.args.kw_defaults] == ["None", "True", "True", "None"]
    assert constructor.returns is None and not constructor.decorator_list
    assert screen.category == "constructor" and screen.exposure == "autoapi"
    assert screen.parameters == screen.accepted_documented_parameters == {
        "parent", "manager", "threaded", "auto_poll", "preview"}
    assert not screen.required_parameters and not screen.accepts_arbitrary_keywords
    assert _documented_parameter_names(screen.docstring) == screen.parameters
    assert screen.variant_count == screen.constructor_prose_variant_count == 1
    assert screen.docless_variant_count == 0
    prior_screen = replace(screen, parameters=screen.parameters - {"preview"},
                           accepted_documented_parameters=(
                               screen.accepted_documented_parameters - {"preview"}))
    replacements = {profile.symbol: prior, job.symbol: prior_job, screen.symbol: prior_screen}
    return [replacements.get(item.symbol, item) for item in callables]


def _validated_prior_example_background_callables(callables):
    """Validate the optional example-fetch mode before restoring the old row."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    fixture = json.loads((root / "tests/data/release_contracts"
        / "411_help_api_changes_2026-10-18.json").read_text(encoding="utf-8"))["example_background"]
    symbol = "spacr.qt.screens.app_screen.AppScreen.load_the_example_screen"
    source_changes = fixture["source_changes"]
    assert set(source_changes) == {
        symbol, "spacr.qt.screens.make_masks.MakeMasksScreen.open_folded",
        "spacr.qt.widgets.regression_results.RegressionResultsPanel.set_frame",
    }
    by_symbol = {item.symbol: item for item in callables}
    assert all(by_symbol[key].docstring == change["after"]
               for key, change in source_changes.items())
    change = fixture["signature_change"]
    assert change["symbol"] == symbol
    assert change["added_optional_parameters"] == ["in_background"]
    item = by_symbol[symbol]
    actual = {key: sorted(value) if isinstance(value, frozenset) else value
              for key, value in vars(item).items() if key != "docstring"}
    assert actual == change["after"]
    assert "in_background" not in item.required_parameters
    assert "in_background" in _documented_parameter_names(item.docstring)
    tree = ast.parse((root / "spacr/qt/screens/app_screen.py").read_text(encoding="utf-8"))
    screen = next(node for node in tree.body
                  if isinstance(node, ast.ClassDef) and node.name == "AppScreen")
    declaration = next(node for node in screen.body
                       if isinstance(node, ast.FunctionDef)
                       and node.name == "load_the_example_screen")
    assert [arg.arg for arg in declaration.args.args] == ["self"]
    assert not declaration.args.posonlyargs
    assert [arg.arg for arg in declaration.args.kwonlyargs] == [
        "download", "kind", "in_background"]
    assert [ast.literal_eval(value) for value in declaration.args.kw_defaults] == [
        True, None, False]
    assert ast.literal_eval(declaration.args.kw_defaults[-1]) is False
    assert ast.unparse(declaration.args.kwonlyargs[-1].annotation) == "bool"
    assert ast.unparse(declaration.returns) == "dict"
    prior = replace(item, parameters=item.parameters - {"in_background"},
                    accepted_documented_parameters=(
                        item.accepted_documented_parameters - {"in_background"}))
    prior_row = {key: sorted(value) if isinstance(value, frozenset) else value
                 for key, value in vars(prior).items() if key != "docstring"}
    assert prior_row == change["before"]
    return [prior if row.symbol == symbol else row for row in callables]


def _validated_prior_weighted_preview_callables(callables):
    """Validate four optional arrivals before replaying the historical census."""
    contracts = {
        "spacr.ml.regression_model": (
            "spacr/ml.py", "function", {"likelihood_weights"}, {"X", "y"},
            {"X", "y", "regression_type", "groups", "alpha", "cov_type",
             "weights", "l1_ratio", "quantile", "hinge_threshold", "huber_t",
             "exposure", "spline_knots", "spline_degree", "group_lasso_lambda",
             "rra_alpha", "rra_permutations", "regression_backend", "verbose",
             "response_name", "transform", "glm_force_identity", "likelihood_weights"},
            "69d59c1112927730b8a3d3075660bfa05041f44e35a9b6192119caa948ebc4ac",
            "003d4c3817aaed1f585f64eb078bb47f2752d3f32c24b981c07d87b0cb2c9796"),
        "spacr.power_model.ModelData": (
            "spacr/power_model.py", "dataclass_constructor",
            {"likelihood_weights", "likelihood_well_ids"},
            {"wells", "genes", "Npositive", "Ntotal", "log10expression"},
            {"wells", "genes", "Npositive", "Ntotal", "log10expression",
             "dropped_wells", "zero_read_wells", "unidentified_genes",
             "likelihood_weights", "likelihood_well_ids"},
            "fa522fe72c850a590a38303d25825bd2cfd34a9ab49d9f25ab7ac3275332978a",
            "7c61b5379ae1ef8d5b2b285132093cf3e90789df881d8d23d1cc5b5fd0d9319c"),
        "spacr.qt.widgets.live_preview.PreviewRequest": (
            "spacr/qt/widgets/live_preview.py", "dataclass_constructor",
            {"cell_mask", "module"}, {"image"},
            {"image", "model", "diameter", "flow_threshold", "cellprob", "channels",
             "object_types", "preprocess_settings", "postprocess_settings",
             "model_note", "cancel", "provenance", "cellprob_maps", "source_path",
             "cell_mask", "module"},
            "9848309f54d38432aaec68dd49cb09f30219ce80f16d8b4dfa8e19809662cc1e",
            "4b32b423fecf0f60adce8ac0b0b05822b30558329f5da200ec59f21a6308ed63"),
    }
    by_symbol = {item.symbol: item for item in callables}
    root = pathlib.Path(__file__).resolve().parents[1]
    for symbol, contract in contracts.items():
        path, category, arrivals, required, parameters, signature_sha, doc_sha = contract
        item = by_symbol[symbol]
        assert item.category == category and item.exposure == "autoapi"
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.constructor_prose_variant_count == 0
        assert not item.accepts_arbitrary_keywords
        assert item.parameters == item.accepted_documented_parameters == parameters
        assert item.required_parameters == required
        assert arrivals <= _documented_parameter_names(item.docstring)
        assert hashlib.sha256(item.docstring.encode()).hexdigest() == doc_sha
        name = symbol.rsplit(".", 1)[1]
        declaration = next(node for node in ast.parse(
            (root / path).read_text(encoding="utf-8")).body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name)
        if isinstance(declaration, ast.FunctionDef):
            signature = declaration.args
            assert ast.literal_eval(_declared_defaults(declaration)["likelihood_weights"]) is None
        else:
            fields = [node for node in declaration.body if isinstance(node, ast.AnnAssign)]
            signature = ast.Module(body=fields, type_ignores=[])
            for field in fields:
                if field.target.id in arrivals:
                    default = field.value
                    if isinstance(default, ast.Call):
                        assert ast.unparse(default.func) == "field"
                        default = next(value.value for value in default.keywords
                                       if value.arg == "default")
                    expected_default = ("" if symbol == "spacr.qt.widgets.live_preview.PreviewRequest"
                                        and field.target.id == "module" else None)
                    assert ast.literal_eval(default) == expected_default
                    if field.target.id == "module":
                        assert ast.unparse(field.annotation) == "str"
        assert hashlib.sha256(_portable_boundary_ast_dump(signature).encode()).hexdigest() == signature_sha
    return [replace(item, parameters=item.parameters - contracts[item.symbol][2],
                    accepted_documented_parameters=(
                        item.accepted_documented_parameters - contracts[item.symbol][2]))
            if item.symbol in contracts else item for item in callables]


def _validated_signed_cell_measurement_arrival(callables):
    """Bind the one signed-cell API's complete source boundary before historical replay."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    arrivals = json.loads((root / "tests/data/release_contracts"
        / "538_signed_cell_measurement_api_arrival_2026-10-24.json").read_text(encoding="utf-8"))
    symbol = "spacr.measure.measure_calibrated_cells"
    assert arrivals.keys() == {symbol}
    item = next(row for row in callables if row.symbol == symbol)
    parameters = {"src", "dst", "channels", "cancelled"}
    assert item.parameters == item.accepted_documented_parameters == parameters
    assert item.required_parameters == {"src", "dst"}
    assert item.category == "function" and item.exposure == "autoapi"
    assert item.variant_count == 1
    assert item.docless_variant_count == item.constructor_prose_variant_count == 0
    assert not item.accepts_arbitrary_keywords
    assert item.docstring == arrivals[symbol]
    assert hashlib.sha256(item.docstring.encode()).hexdigest() == "33ccf9911ea4d8d4e03931535c71f9392870258bc008a32a676602ece361f2f3"
    assert _documented_parameter_names(item.docstring) == parameters
    tree = ast.parse((root / "spacr/measure.py").read_text(encoding="utf-8"))
    declaration = next(node for node in tree.body
                       if isinstance(node, ast.FunctionDef) and node.name == "measure_calibrated_cells")
    assert _clean_doc(declaration) == item.docstring
    assert not declaration.decorator_list and declaration.returns is None
    assert not declaration.args.posonlyargs and not declaration.args.defaults
    assert not declaration.args.vararg and not declaration.args.kwarg
    assert [argument.arg for argument in declaration.args.args] == ["src"]
    assert [argument.arg for argument in declaration.args.kwonlyargs] == ["dst", "channels", "cancelled"]
    assert all(argument.annotation is None for argument in (
        declaration.args.args + declaration.args.kwonlyargs))
    assert declaration.args.kw_defaults[0] is None
    assert all(isinstance(value, ast.Constant) and value.value is None
               for value in declaration.args.kw_defaults[1:])
    return callables


def _portable_boundary_ast_dump(node):
    """Keep pinned structural hashes stable across empty AST schema additions."""
    import copy

    canonical = copy.deepcopy(node)
    for declaration in ast.walk(canonical):
        if isinstance(declaration, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if "type_params" not in declaration._fields:
                declaration._fields = (*declaration._fields, "type_params")
            if not hasattr(declaration, "type_params"):
                declaration.type_params = []
    options = {"include_attributes": False}
    if "show_empty" in inspect.signature(ast.dump).parameters:
        options["show_empty"] = True
    return ast.dump(canonical, **options)


def test_boundary_ast_hash_preserves_semantics_across_empty_generic_schemas():
    import copy

    declaration = ast.parse("def boundary(value: bool) -> bool:\n    return value\n").body[0]
    legacy = copy.deepcopy(declaration)
    legacy._fields = tuple(field for field in legacy._fields if field != "type_params")
    if hasattr(legacy, "type_params"):
        del legacy.type_params
    expected = _portable_boundary_ast_dump(declaration)
    assert _portable_boundary_ast_dump(legacy) == expected
    legacy.body[0].value = ast.Constant(value=False)
    assert _portable_boundary_ast_dump(legacy) != expected
    parameterized = copy.deepcopy(declaration)
    parameterized.type_params = [ast.Name(id="T", ctx=ast.Load())]
    assert _portable_boundary_ast_dump(parameterized) != expected


def _validated_ops_phenotype_path_callables(callables):
    """Check the twelve public OPS phenotype path functions against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "ops_phenotype_path_api_arrivals_2026-11-05.json").read_text(encoding="utf-8"))
    from tests.test_documentation_i18n import _current_1008a2_ops_api
    entries = _current_1008a2_ops_api(entries)
    # The two nested path helpers of ops_engine._ph_fields are not public callables.
    symbols = {key for key in entries if not key.startswith("spacr.ops_engine.")}
    assert len(symbols) == 12 and len(entries) == 14
    found = {item.symbol: item for item in callables if item.symbol in symbols}
    assert found.keys() == symbols
    for symbol, item in found.items():
        module, _, name = symbol.rpartition(".")
        tree = ast.parse((root / (module.replace(".", "/") + ".py")).read_text(encoding="utf-8"))
        declarations = [node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == name]
        assert len(declarations) == 1
        arguments = declarations[0].args
        names = {arg.arg for arg in arguments.posonlyargs + arguments.args + arguments.kwonlyargs}
        assert item.category == "function" and item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters == names
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert not item.accepts_arbitrary_keywords
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in symbols]


def _validated_recruitment_confounders_callables(callables):
    """Check the five public recruitment_confounders functions against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "recruitment_confounders_api_arrivals_2026-11-05.json").read_text(encoding="utf-8"))
    # The module docstring is documented but is not a callable.
    symbols = {key for key in entries if key != "spacr.recruitment_confounders"}
    assert len(symbols) == 5 and len(entries) == 6
    found = {item.symbol: item for item in callables if item.symbol in symbols}
    assert found.keys() == symbols
    for symbol, item in found.items():
        module, _, name = symbol.rpartition(".")
        tree = ast.parse((root / (module.replace(".", "/") + ".py")).read_text(encoding="utf-8"))
        declarations = [node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == name]
        assert len(declarations) == 1
        arguments = declarations[0].args
        names = {arg.arg for arg in arguments.posonlyargs + arguments.args + arguments.kwonlyargs}
        assert item.category == "function" and item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters == names
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert not item.accepts_arbitrary_keywords
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in symbols]


def _validated_assay_panels_callables(callables):
    """Check the eighteen assay_panels and well-density functions against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "assay_panels_api_arrivals_2026-11-06.json").read_text(encoding="utf-8"))
    # The module docstring is documented but is not a callable, and the two
    # nested helpers of the recruitment control panels are not public callables.
    symbols = {key for key in entries if key != "spacr.assay_panels"
               and not key.startswith("spacr.submodules._")}
    assert len(symbols) == 18 and len(entries) == 21
    found = {item.symbol: item for item in callables if item.symbol in symbols}
    assert found.keys() == symbols
    for symbol, item in found.items():
        module, _, name = symbol.rpartition(".")
        tree = ast.parse((root / (module.replace(".", "/") + ".py")).read_text(encoding="utf-8"))
        declarations = [node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == name]
        assert len(declarations) == 1
        arguments = declarations[0].args
        names = {arg.arg for arg in arguments.posonlyargs + arguments.args + arguments.kwonlyargs}
        assert item.category == "function" and item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters == names
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert not item.accepts_arbitrary_keywords
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in symbols]


def _validated_embed_store_callables(callables):
    """Check the public crop-store embedding step against its source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "embed_store_api_arrivals_2026-11-06.json").read_text(encoding="utf-8"))
    # The two nested job callbacks of the screen's export step are not public callables.
    symbols = {key for key in entries if ".EmbeddingsScreen." not in key}
    assert symbols == {"spacr.embeddings.embed_store"} and len(entries) == 3
    found = {item.symbol: item for item in callables if item.symbol in symbols}
    assert found.keys() == symbols
    tree = ast.parse((root / "spacr/embeddings.py").read_text(encoding="utf-8"))
    declarations = [node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "embed_store"]
    assert len(declarations) == 1
    arguments = declarations[0].args
    names = {arg.arg for arg in arguments.posonlyargs + arguments.args + arguments.kwonlyargs}
    item = found["spacr.embeddings.embed_store"]
    assert item.category == "function" and item.exposure == "autoapi"
    assert item.parameters == item.accepted_documented_parameters == names
    assert item.variant_count == 1 and item.docless_variant_count == 0
    assert not item.accepts_arbitrary_keywords
    assert item.docstring == entries["spacr.embeddings.embed_store"]
    return [item for item in callables if item.symbol not in symbols]


def _validated_moa_profiles_callables(callables):
    """Check the treatment-profile and MoA evaluation functions against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "moa_profiles_api_arrivals_2026-11-06.json").read_text(encoding="utf-8"))
    symbols = set(entries)
    assert symbols == {"spacr.embeddings.aggregate_profiles",
                        "spacr.embeddings.evaluate_moa"}
    found = {item.symbol: item for item in callables if item.symbol in symbols}
    assert found.keys() == symbols
    tree = ast.parse((root / "spacr/embeddings.py").read_text(encoding="utf-8"))
    for symbol in sorted(symbols):
        declarations = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == symbol.rsplit(".", 1)[1]]
        assert len(declarations) == 1
        arguments = declarations[0].args
        names = {arg.arg for arg in arguments.posonlyargs + arguments.args + arguments.kwonlyargs}
        item = found[symbol]
        assert item.category == "function" and item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters == names
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert not item.accepts_arbitrary_keywords
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in symbols]


def _validated_per_cell_export_callables(callables):
    """Check the per-cell join and its export against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "per_cell_export_api_arrivals_2026-11-07.json").read_text(encoding="utf-8"))
    symbols = set(entries)
    assert symbols == {"spacr.sp_stats.per_cell_table",
                        "spacr.sp_stats.export_per_cell"}
    found = {item.symbol: item for item in callables if item.symbol in symbols}
    assert found.keys() == symbols
    tree = ast.parse((root / "spacr/sp_stats.py").read_text(encoding="utf-8"))
    for symbol in sorted(symbols):
        declarations = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == symbol.rsplit(".", 1)[1]]
        assert len(declarations) == 1
        arguments = declarations[0].args
        names = {arg.arg for arg in arguments.posonlyargs + arguments.args + arguments.kwonlyargs}
        item = found[symbol]
        assert item.category == "function" and item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters == names
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert not item.accepts_arbitrary_keywords
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in symbols]


def _validated_division_analysis_callables(callables):
    """Check the division analysis functions and its results panel against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "division_analysis_api_arrivals_2026-11-07.json").read_text(encoding="utf-8"))
    pooling = json.loads((root / "tests/data/release_contracts"
        / "864_867_division_units_bootstrap_api_arrivals_2026-11-08.json").read_text(encoding="utf-8"))
    assert set(pooling) == {"spacr.division_analysis.pool_division_movies",
                            "spacr.division_analysis.movie_effect_size",
                            "spacr.division_analysis.calibrate_divisions"}
    panel = "spacr.qt.widgets.division_panel.DivisionAnalysisPanel"
    functions = {f"spacr.division_analysis.{name}" for name in (
        "lineage_from_tracks", "analyse_divisions", "division_figures",
        "write_division_results", "read_division_results")}
    kinds = {**{symbol: "function" for symbol in functions}, panel: "constructor",
             f"{panel}.browse": "method", f"{panel}.load_folder": "method"}
    assert set(entries) == set(kinds) | {"spacr.qt.widgets.division_panel"}
    kinds.update({symbol: "function" for symbol in pooling})
    entries = {**entries, **pooling}
    found = {item.symbol: item for item in callables if item.symbol in kinds}
    assert found.keys() == kinds.keys()
    module_tree = ast.parse((root / "spacr/division_analysis.py").read_text(encoding="utf-8"))
    panel_tree = ast.parse((root / "spacr/qt/widgets/division_panel.py").read_text(encoding="utf-8"))
    panel_class = next(node for node in panel_tree.body
                       if isinstance(node, ast.ClassDef) and node.name == "DivisionAnalysisPanel")
    for symbol, kind in sorted(kinds.items()):
        name = "__init__" if kind == "constructor" else symbol.rsplit(".", 1)[1]
        body = module_tree.body if kind == "function" else panel_class.body
        declarations = [node for node in body
                        if isinstance(node, ast.FunctionDef) and node.name == name]
        assert len(declarations) == 1
        arguments = declarations[0].args
        names = {arg.arg for arg in arguments.posonlyargs + arguments.args + arguments.kwonlyargs}
        names.discard("self")
        item = found[symbol]
        assert item.category == kind and item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters == names
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert not item.accepts_arbitrary_keywords
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in kinds]


def _validated_ops_ownership_flatfield_funk_callables(callables):
    """Check the OPS ownership, flat-field and Funk feature functions against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "ops_ownership_flatfield_funk_api_arrivals_2026-11-07.json").read_text(encoding="utf-8"))
    symbols = {key for key in entries if key != "spacr.ops_flatfield"}
    assert len(symbols) == 17 and len(entries) == 18
    found = {item.symbol: item for item in callables if item.symbol in symbols}
    assert found.keys() == symbols
    for symbol, item in found.items():
        module, _, name = symbol.rpartition(".")
        tree = ast.parse((root / (module.replace(".", "/") + ".py")).read_text(encoding="utf-8"))
        declarations = [node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == name]
        assert len(declarations) == 1
        arguments = declarations[0].args
        names = {arg.arg for arg in arguments.posonlyargs + arguments.args + arguments.kwonlyargs}
        assert item.category == "function" and item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters == names
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in symbols]


def _validated_ops_tvn_clusters_mitotic_callables(callables):
    """Check the OPS TVN, cluster benchmark and mitotic classifier callables against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    kinds = {}
    entries = {}
    for contract, module, count in (
            ("854_ops_tvn_api_arrivals_2026-11-07.json", "spacr.ops_tvn", 10),
            ("855_ops_clusters_api_arrivals_2026-11-07.json", "spacr.ops_clusters", 19),
            ("856_ops_mitotic_api_arrivals_2026-11-07.json", "spacr.ops_mitotic", 9)):
        contract_entries = json.loads((root / "tests/data/release_contracts" / contract)
                                      .read_text(encoding="utf-8"))
        assert len(contract_entries) == count and module in contract_entries
        entries.update(contract_entries)
        for symbol in contract_entries:
            if symbol != module:
                kinds[symbol] = "function"
    tvn_model = "spacr.ops_tvn.TVNModel"
    kinds[tvn_model] = "dataclass_constructor"
    kinds[f"{tvn_model}.standardise"] = "method"
    kinds[f"{tvn_model}.transform"] = "method"
    assert len(entries) == 38 and len(kinds) == 35
    found = {item.symbol: item for item in callables if item.symbol in kinds}
    assert found.keys() == kinds.keys()
    trees = {}
    for symbol, kind in sorted(kinds.items()):
        item = found[symbol]
        assert item.category == kind and item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert not item.accepts_arbitrary_keywords
        assert item.docstring == entries[symbol]
        if kind == "dataclass_constructor":
            continue
        module = "spacr." + symbol.split(".")[1]
        tree = trees.setdefault(module, ast.parse(
            (root / (module.replace(".", "/") + ".py")).read_text(encoding="utf-8")))
        body = tree.body
        if kind == "method":
            body = next(node for node in tree.body
                        if isinstance(node, ast.ClassDef) and node.name == "TVNModel").body
        declarations = [node for node in body if isinstance(node, ast.FunctionDef)
                        and node.name == symbol.rsplit(".", 1)[1]]
        assert len(declarations) == 1
        arguments = declarations[0].args
        names = {arg.arg for arg in arguments.posonlyargs + arguments.args + arguments.kwonlyargs}
        if arguments.kwarg is not None:
            names.add(arguments.kwarg.arg)
        names.discard("self")
        assert item.parameters == names
    return [item for item in callables if item.symbol not in kinds]


def _validated_public_datasets_callables(callables):
    """Check the public dataset fetcher's functions against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "750_public_datasets_api_arrivals_2026-11-08.json").read_text(encoding="utf-8"))
    assert len(entries) == 11 and "spacr.public_datasets" in entries
    symbols = {f"spacr.public_datasets.{name}" for name in (
        "archive_base_url", "check_completeness", "download_file", "fetch_dataset",
        "list_ftp", "list_http_index", "main", "public_dataset_defaults", "read_manifest")}
    assert set(entries) == symbols | {"spacr.public_datasets",
                                      "spacr.public_datasets.DownloadError"}
    found = {item.symbol: item for item in callables if item.symbol in symbols}
    assert found.keys() == symbols
    tree = ast.parse((root / "spacr/public_datasets.py").read_text(encoding="utf-8"))
    for symbol, item in found.items():
        name = symbol.rsplit(".", 1)[1]
        declarations = [node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == name]
        assert len(declarations) == 1
        arguments = declarations[0].args
        names = {arg.arg for arg in arguments.posonlyargs + arguments.args + arguments.kwonlyargs}
        assert item.category == "function" and item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters == names
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert not item.accepts_arbitrary_keywords
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_published_reference_callables(callables):
    """Check the published-reference comparison's functions against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "751_published_reference_api_arrivals_2026-11-09.json").read_text(encoding="utf-8"))
    assert len(entries) == 8 and "spacr.published_reference" in entries
    symbols = {f"spacr.published_reference.{name}" for name in (
        "compare_to_reference", "main", "match_reference", "plot_reference_agreement",
        "published_reference_defaults", "read_reference", "reference_agreement")}
    assert set(entries) == symbols | {"spacr.published_reference"}
    found = {item.symbol: item for item in callables if item.symbol in symbols}
    assert found.keys() == symbols
    tree = ast.parse((root / "spacr/published_reference.py").read_text(encoding="utf-8"))
    for symbol, item in found.items():
        name = symbol.rsplit(".", 1)[1]
        declarations = [node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == name]
        assert len(declarations) == 1
        arguments = declarations[0].args
        names = {arg.arg for arg in arguments.posonlyargs + arguments.args + arguments.kwonlyargs}
        assert item.category == "function" and item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters == names
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert not item.accepts_arbitrary_keywords
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_865_866_budding_prediction_callables(callables):
    """Check the budding cycle model and the division predictor against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "865_866_budding_prediction_api_arrivals_2026-11-09.json").read_text(encoding="utf-8"))
    budding = {f"spacr.division_analysis.{name}" for name in (
        "bud_contacts", "budding_cytokinesis", "budding_cycles", "add_budding_cycles")}
    prediction = {f"spacr.division_prediction.{name}" for name in (
        "division_prediction_features", "predict_divisions", "division_prediction_figure",
        "write_division_prediction", "read_division_prediction")}
    symbols = budding | prediction
    assert set(entries) == symbols | {"spacr.division_prediction"}
    found = {item.symbol: item for item in callables if item.symbol in symbols}
    assert found.keys() == symbols
    trees = {module: ast.parse((root / f"spacr/{module}.py").read_text(encoding="utf-8"))
             for module in ("division_analysis", "division_prediction")}
    for symbol, item in found.items():
        module, name = symbol.split(".")[1:]
        declarations = [node for node in trees[module].body
                        if isinstance(node, ast.FunctionDef) and node.name == name]
        assert len(declarations) == 1
        arguments = declarations[0].args
        names = {arg.arg for arg in arguments.posonlyargs + arguments.args + arguments.kwonlyargs}
        assert item.category == "function" and item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters == names
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert not item.accepts_arbitrary_keywords
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_moa_benchmark_callables(callables):
    """Check the leave-one-compound-out MoA benchmark's functions against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "795_moa_benchmark_api_arrivals_2026-11-09.json").read_text(encoding="utf-8"))
    assert len(entries) == 10 and "spacr.moa_benchmark" in entries
    symbols = {f"spacr.moa_benchmark.{name}" for name in (
        "loco_nearest_neighbour", "loco_supervised", "majority_class_control", "main",
        "moa_benchmark", "moa_benchmark_defaults", "run_moa_benchmark",
        "shuffled_label_control", "write_moa_benchmark")}
    assert set(entries) == symbols | {"spacr.moa_benchmark"}
    found = {item.symbol: item for item in callables if item.symbol in symbols}
    assert found.keys() == symbols
    tree = ast.parse((root / "spacr/moa_benchmark.py").read_text(encoding="utf-8"))
    for symbol, item in found.items():
        name = symbol.rsplit(".", 1)[1]
        declarations = [node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == name]
        assert len(declarations) == 1
        arguments = declarations[0].args
        names = {arg.arg for arg in arguments.posonlyargs + arguments.args + arguments.kwonlyargs}
        assert item.category == "function" and item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters == names
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert not item.accepts_arbitrary_keywords
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_bmc_paper_items_callables(callables):
    """Check the public callables of the BMC paper items 871-911 against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "871_911_bmc_paper_items_api_arrivals_2026-11-09.json").read_text(encoding="utf-8"))
    from tests.test_ops_fdr_never_1014 import _current_never_api
    entries = _current_never_api(entries)
    from tests.test_ops_neighbour_sources_1013 import _current_neighbour_api
    entries = _current_neighbour_api(entries)
    from tests.phtables_store_api_hooks import _current_phtables_api
    entries = _current_phtables_api(entries)
    from tests.l5_api_hooks import _current_l5_api
    entries = _current_l5_api(entries)
    from tests.genotype_1023_api_hooks import _current_1023_api
    entries = _current_1023_api(entries)
    from tests.api_docs_successor_hooks import _current_api_docs_2026_12_25
    entries = _current_api_docs_2026_12_25(entries)
    assert len(entries) == 169
    assert {"spacr.ops_decode", "spacr.ops_reference"} <= entries.keys()
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert len(found) == 135
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_bmc_paper_items_2_callables(callables):
    """Check the public callables of the second BMC paper-item integration against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "884_911_bmc_paper_items_2_api_arrivals_2026-11-10.json").read_text(encoding="utf-8"))
    from tests.test_ops_phfields_sources import _current_phfields_api
    entries = _current_phfields_api(entries)
    from tests.l5_api_hooks import _current_l5_api
    entries = _current_l5_api(entries)
    from tests.api_docs_successor_hooks import _current_api_docs_2026_12_25
    entries = _current_api_docs_2026_12_25(entries)
    assert len(entries) == 376
    assert {"spacr.gene_graph", "spacr.ops_run_infra", "spacr.channel_models"} <= entries.keys()
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert len(found) == 351
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_bmc_paper_items_3_callables(callables):
    """Check the public callables of the third BMC paper-item integration (912-917) and the Model Zoo show hook against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "912_917_bmc_paper_items_3_api_arrivals_2026-11-10.json").read_text(encoding="utf-8"))
    from tests.api_docs_successor_hooks import _current_api_docs_2026_12_25
    entries = _current_api_docs_2026_12_25(entries)
    assert len(entries) == 54
    assert {"spacr.ops_scoring", "spacr.ops_flatfield.run_flat_phases",
            "spacr.qt.screens.model_zoo.ModelZooScreen.showEvent"} <= entries.keys()
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert len(found) == 53
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_bmc_paper_items_4_callables(callables):
    """Check the public callables of the fourth BMC paper-item integration (918-923) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "918_923_bmc_paper_items_4_api_arrivals_2026-11-11.json").read_text(encoding="utf-8"))
    from tests.test_ops_fdr_never_1014 import _current_never_api
    entries = _current_never_api(entries)
    from tests.test_ops_neighbour_sources_1013 import _current_neighbour_api
    entries = _current_neighbour_api(entries)
    assert len(entries) == 112
    assert {"spacr.cpg_cropped", "spacr.ops_prefix", "spacr.ops_image_umap",
            "spacr.ops_large_sites", "spacr.ops_decode.run_compare_masks",
            "spacr.ops_scoring.score_profile_benchmarks"} <= entries.keys()
    from tests.api_docs_successor_hooks import _current_api_docs_2026_12_25
    entries = _current_api_docs_2026_12_25(entries)
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert len(found) == 108
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_annotate_jump_callables(callables):
    """Check the public callables of the jump to Annotate against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "annotate_jump_api_arrivals_2026-11-11.json").read_text(encoding="utf-8"))
    assert set(entries) == {
        "spacr.qt.linked_selection.LinkedSelection.deliver_request",
        "spacr.qt.linked_selection.LinkedSelection.register_object_navigator",
        "spacr.qt.linked_selection.LinkedSelection.unregister_object_navigator",
        "spacr.qt.linked_selection.object_database_context",
    }
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_png_list_annotation_callables(callables):
    """Check the public callables that save Graph Builder annotations to png_list (issue #186) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "issue_186_png_list_annotations_api_arrivals_2026-11-11.json").read_text(encoding="utf-8"))
    assert set(entries) == {
        "spacr.condition_annotations.save_annotations_to_png_list",
        "spacr.condition_annotations.saved_png_list_annotation",
        "spacr.qt.screens.graph_builder.GraphBuilderScreen.save_annotations",
    }
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_gate_editor_png_list_callables(callables):
    """Check the Gate Editor's public png_list annotation save against its source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "gate_editor_png_list_annotations_api_arrivals_2026-11-12.json").read_text(encoding="utf-8"))
    assert set(entries) == {"spacr.qt.screens.gate_editor.GateEditorScreen.save_annotations"}
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_consensus_bench_928_929_callables(callables):
    """Check the public callables of items 928 and 929 (guide-bootstrap consensus clustering and the calibrated cluster test) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "928_929_ops_consensus_bench_api_arrivals_2026-11-12.json").read_text(encoding="utf-8"))
    from tests.api_docs_successor_hooks import _current_api_docs_2026_12_25
    entries = _current_api_docs_2026_12_25(entries)
    assert set(entries) == {
        "spacr.ops_clusters.calibrated_reference",
        "spacr.ops_clusters.calibration_gate",
        "spacr.ops_clusters.call_effects",
        "spacr.ops_clusters.cluster_bench_test_phase",
        "spacr.ops_clusters.cluster_consensus_phase",
        "spacr.ops_clusters.coclustering_matrix",
        "spacr.ops_clusters.consensus_partition",
        "spacr.ops_clusters.consensus_stability",
        "spacr.ops_clusters.guide_bootstrap_consensus",
        "spacr.ops_clusters.guide_bootstrap_profiles",
        "spacr.ops_clusters.jitter_rows",
        "spacr.ops_clusters.match_count",
        "spacr.ops_clusters.match_resolution",
        "spacr.ops_clusters.noise_floor_margin",
        "spacr.ops_clusters.paired_replicate_test",
        "spacr.ops_clusters.partition_units",
        "spacr.ops_clusters.signflip_exact",
        "spacr.ops_clusters.single_partition",
        "spacr.ops_clusters.size_matched_null",
        "spacr.ops_clusters.stack_units",
        "spacr.ops_clusters.target_cluster_count",
        "spacr.ops_clusters.two_level_ci",
    }
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_threshold_auto_939_callables(callables):
    """Check the public callables of item 939 (automatic genotyping thresholds) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "939_ops_decode_threshold_auto_api_arrivals_2026-11-13.json").read_text(encoding="utf-8"))
    from tests.test_ops_fdr_never_1014 import _current_never_api
    entries = _current_never_api(entries)
    assert set(entries) == {
        "spacr.ops_decode.choose_well_thresholds",
        "spacr.ops_decode.threshold_settings",
    }
    from tests.api_docs_successor_hooks import _current_api_docs_2026_12_25
    entries = _current_api_docs_2026_12_25(entries)
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_point_mode_957_callables(callables):
    """Check the public callables of item 957 (Make Masks point mode) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "957_make_masks_point_mode_api_arrivals_2026-11-15.json").read_text(encoding="utf-8"))
    assert len(entries) == 23
    assert all(symbol.split(".")[:2] == ["spacr", "point_annotation"]
               or symbol.split(".")[:3] == ["spacr", "qt", "point_annotator"]
               for symbol in entries)
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert len(found) == 18
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_mask_vram_945_callables(callables):
    """Check the public callables of item 945 (the large-site mask step under a VRAM cap) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "945_ops_large_site_mask_vram_api_arrivals_2026-11-14.json").read_text(encoding="utf-8"))
    assert set(entries) == {
        "spacr.ops_large_sites.flow_check_bands",
        "spacr.ops_large_sites.mask_step_bytes",
        "spacr.ops_large_sites.summarise_mask_steps",
    }
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_hybrid_profile_stage3_callables(callables):
    """Check the public callables of the OPS stage 3 Hybrid profile (cells_to_profiles, hybrid_profile_rows) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "stage3_hybrid_profile_api_arrivals_2026-11-13.json").read_text(encoding="utf-8"))
    assert set(entries) == {
        "spacr.ops_reference.hybrid_profile_rows",
        "spacr.ops_tvn.cells_to_profiles",
    }
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_tile_affine_930_callables(callables):
    """Check the public callables of item 930 (per-tile affine alignment of phenotype fields) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "930_ops_tile_affine_api_arrivals_2026-11-13.json").read_text(encoding="utf-8"))
    assert set(entries) == {
        "spacr.ops_merge.affine_polish",
        "spacr.ops_merge.affine_within_bounds",
        "spacr.ops_merge.tile_affine_to_well",
        "spacr.ops_merge.tile_affine_transform",
    }
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_nuclear_flatfield_933_callables(callables):
    """Check the public callables of item 933 (the nuclear-median estimator of the general illumination correction) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "933_illumination_nuclear_flatfield_api_arrivals_2026-11-13.json").read_text(encoding="utf-8"))
    assert set(entries) == {
        "spacr.illumination.NuclearIlluminationField",
        "spacr.illumination.NuclearIlluminationField.describe",
        "spacr.illumination.estimate_nuclear_illumination",
        "spacr.illumination.validate_illumination",
    }
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_aggregation_defaults_937_callables(callables):
    """Check the public callables of item 937 (a default aggregation for every measured feature) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "937_aggregation_feature_defaults_api_arrivals_2026-11-13.json").read_text(encoding="utf-8"))
    assert set(entries) == {
        "spacr.merge_tables.aggregate_by_feature",
        "spacr.merge_tables.circmean_axial",
        "spacr.merge_tables.summary_aggregation_plan",
    }
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_stitch_core_936_940_callables(callables):
    """Check the public callables of items 936 and 940 (the shared stitch core and placement seeds) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "936_940_stitch_core_api_arrivals_2026-11-13.json").read_text(encoding="utf-8"))
    assert set(entries) == {
        "spacr.align.write_windows",
        "spacr.stitch_core.StripRegistration",
        "spacr.stitch_core.feather_weights",
        "spacr.stitch_core.load_phenotype_placement_seed",
        "spacr.stitch_core.load_placement_seed",
        "spacr.stitch_core.ops_seed_from_db",
        "spacr.stitch_core.phenotype_raster_from_seed",
        "spacr.stitch_core.register_strip_pair",
        "spacr.stitch_core.seed_to_placements",
        "spacr.stitch_core.solve_positions",
        "spacr.stitch_core.validate_placement_seed",
        "spacr.stitch_core.write_placement_seed",
    }
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_optional_families_941_callables(callables):
    """Check the public callable of item 941 (slow profiling families off by default) against its source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "941_measure_optional_families_api_arrivals_2026-11-13.json").read_text(encoding="utf-8"))
    assert set(entries) == {"spacr.measure.profile_optional_families"}
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_autotune_942_callables(callables):
    """Check the public callables of item 942 (joint decode auto-tuning, prefix decoys) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "942_ops_autotune_api_arrivals_2026-11-14.json").read_text(encoding="utf-8"))
    assert set(entries) == {"spacr.ops_decode.tune_thresholds",
                            "spacr.ops_decode.write_tuning_curve",
                            "spacr.ops_prefix.prefix_decoy_library"}
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_fdr_calibration_949_callables(callables):
    """Check the public callables of item 949 (shuffle-calibrated FDR, near-miss decoys) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "949_ops_fdr_calibration_api_arrivals_2026-11-16.json").read_text(encoding="utf-8"))
    from tests.test_ops_fdr_never_1014 import _current_never_api
    entries = _current_never_api(entries)
    assert set(entries) == {"spacr.ops_decode.calibrate_fdr_scale",
                            "spacr.ops_decode.shuffle_call_rate",
                            "spacr.ops_prefix.prefix_nearmiss_decoys"}
    from tests.api_docs_successor_hooks import _current_api_docs_2026_12_25
    entries = _current_api_docs_2026_12_25(entries)
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_fdr_sweep_955_callables(callables):
    """Check the public callable of item 955 (the matched-FDR sweep) against its source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "955_ops_fdr_sweep_api_arrivals_2026-11-16.json").read_text(encoding="utf-8"))
    assert set(entries) == {"spacr.ops_prefix.fdr_sweep"}
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_pairs_consensus_948_callables(callables):
    """Check the public callables of item 948 (the gene-pairs consensus mode) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "948_ops_pairs_consensus_api_arrivals_2026-11-15.json").read_text(encoding="utf-8"))
    assert set(entries) == {"spacr.ops_clusters.snf_fuse",
                            "spacr.ops_clusters.phase_guide_medians",
                            "spacr.ops_clusters.phase_view",
                            "spacr.ops_clusters.fused_phate_graph",
                            "spacr.ops_clusters.leiden_short",
                            "spacr.ops_clusters.pairs_bootstrap_consensus"}
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_voyager3_973_callables(callables):
    """Check the public callables of item 973 (Voyager3 cluster annotation) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "973_ops_voyager3_api_arrivals_2026-11-17.json").read_text(encoding="utf-8"))
    assert len(entries) == 9
    assert all(symbol.split(".")[:2] == ["spacr", "voyager3"]
               or symbol.split(".")[:3] == ["spacr", "qt", "voyager3_panel"]
               for symbol in entries)
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert len(found) == 7
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_field_cache_callables(callables):
    """Check the new public callable of the field-cache nucleus positions against its source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "cachepos_ops_field_cache_api_arrivals_2026-11-20.json").read_text(encoding="utf-8"))
    assert set(entries) == {"spacr.ops_decode.cached_neighbours"}
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_figprefs_callables(callables):
    """Check spacr.figures.style.pipeline_figures (figures of runs outside the GUI ignore the preferences) against its source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "figprefs_pipeline_figures_api_arrivals_2026-11-19.json").read_text(encoding="utf-8"))
    assert set(entries) == {"spacr.figures.style.pipeline_figures"}
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_figstyle_callables(callables):
    """Check the figure-layer callables of the spacr-graphs rules (spacr.figures.style) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "figstyle_spacr_graphs_api_arrivals_2026-11-19.json").read_text(encoding="utf-8"))
    from tests.test_graphstyle_api_contract import _graphstyle_api_contracts
    revised = _graphstyle_api_contracts()["symbols"]
    entries = {symbol: revised[symbol]["before"] if revised.get(symbol, {}).get("change") == "changed" else body
               for symbol, body in entries.items()}
    assert len(entries) == 9
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_r2_nuclei_965_callables(callables):
    """Check the public callable of item 965 (the small-nucleus merge of the large-site path) against its source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "965_ops_large_site_r2_nuclei_api_arrivals_2026-11-16.json").read_text(encoding="utf-8"))
    assert set(entries) == {"spacr.ops_large_sites.merge_small_nuclei"}
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_spacr_store_974_callables(callables):
    """Check the public callables of item 974 (the spaCR store, spacr.store) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "974_spacr_store_api_arrivals_2026-11-17.json").read_text(encoding="utf-8"))
    from tests.api_docs_successor_hooks import _current_api_docs_2026_12_25
    entries = _current_api_docs_2026_12_25(entries)
    assert len(entries) == 16 and "spacr.store.Store.query" in entries
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys() - {
        "spacr.store", "spacr.store.Store.__enter__",
        "spacr.store.Store.__exit__"}
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_ops_settings_layout_969_callables(callables):
    """Check the public callables of item 969 (OPS panel labels and the Power module's OPS power curve) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "969_ops_settings_layout_api_arrivals_2026-11-17.json").read_text(encoding="utf-8"))
    assert set(entries) == {"spacr.qt.screens.power.ops_power_settings",
                            "spacr.qt.screens.power.run_ops_power_curve",
                            "spacr.qt.screens.settings_model.app_setting_label"}
    found = {item.symbol: item for item in callables if item.symbol in entries}
    # The Power screen's module names its public functions in ``__all__``
    # and the two new ones are not listed there, so this callable inventory
    # does not see them; the API catalog, which reads every documented
    # function, does, and the other contract checks count all three.
    assert found.keys() == {"spacr.qt.screens.settings_model.app_setting_label"}
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_codex_issues_1119_callables(callables):
    """Check the public callables of the issue #188-#193 landing (figure font, translocation score) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "codex_issues_1119_api_arrivals_2026-11-19.json").read_text(encoding="utf-8"))
    assert set(entries) == {"spacr.figure_font.require_figure_font",
                            "spacr.gene_measurement_compare.translocation_gene_scores"}
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert len(found) == 2
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_ome_zarr_983_callables(callables):
    """Check the public callables of items 983/984 (spacr.image_store, spacr.crop_store and three spacr.crops functions) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "983_ome_zarr_images_and_crops_api_arrivals_2026-11-19.json").read_text(encoding="utf-8"))
    assert len(entries) == 49 and "spacr.crop_store.OmeZarrCropSource.get" in entries
    from tests.test_documentation_i18n import _current_1007_ome_zarr_api
    entries = _current_1007_ome_zarr_api(entries)
    from tests.api_docs_successor_hooks import _current_api_docs_2026_12_25
    entries = _current_api_docs_2026_12_25(entries)
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys() - {"spacr.crop_store", "spacr.image_store"}
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
        if symbol == "spacr.image_store.PlateWriter":
            # Item 0aj (2026-11-24): store_path, shards and attributes
            # write the project's fov.ome.zarr; all three are keyword-only.
            assert item.parameters == {"root", "plate", "channel_names", "spacing",
                                       "ngff_version", "registration",
                                       "store_path", "shards", "attributes"}
            assert item.required_parameters == {"root", "plate"}
            assert not item.accepts_arbitrary_keywords
    return [item for item in callables if item.symbol not in entries]


def _validated_measure_blocks_1008a_callables(callables):
    """Check the public callables of item 1008 part A (the per-cell blocks of spacr.measure) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "1008a_measure_block_families_api_arrivals_2026-11-21.json").read_text(encoding="utf-8"))
    assert set(entries) == {"spacr.measure.measure_block_families"}
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_ome_zarr_upgrade_1007b_callables(callables):
    """Check the public callables of item 1007 lane B (the OME-Zarr 0.5 to 0.6 converter) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "1007b_ome_zarr_upgrade_api_arrivals_2026-11-21.json").read_text(encoding="utf-8"))
    assert set(entries) == {"spacr.ome_zarr_convert.upgrade_ngff"}
    ui_entries = json.loads((root / "tests/data/release_contracts"
        / "1007b_convert_upgrade_api_arrivals_2026-11-22.json").read_text(encoding="utf-8"))
    assert set(ui_entries) == {"spacr.qt.screens.convert.ConvertScreen.run_ngff_upgrade"}
    assert not entries.keys() & ui_entries.keys()
    entries = {**entries, **ui_entries}
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_ome_zarr_ngff06_1007_callables(callables):
    """Check the public callables of item 1007 (OME-Zarr NGFF 0.6, spacr.ome_zarr) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "1007_ome_zarr_ngff06_api_arrivals_2026-11-21.json").read_text(encoding="utf-8"))
    assert set(entries) == {"spacr.ome_zarr.multiscale_to_ngff05",
                            "spacr.ome_zarr.multiscale_to_ngff06",
                            "spacr.ome_zarr.transformation_matrix"}
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_ome_zarr_registration_1007c_callables(callables):
    """Validate the exact new registration API before projecting the old pin."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "1007c_ome_zarr_registration_api_arrivals_2026-11-21.json").read_text(encoding="utf-8"))
    assert set(entries) == {"spacr.ome_zarr_registration",
                            "spacr.ome_zarr_registration.registration_metadata"}
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == {"spacr.ome_zarr_registration.registration_metadata"}
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_colocalisation_otsu_1008b_callables(callables):
    """Validate the exact item 1008B colocalisation API before the old census."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "1008b_colocalisation_otsu_api_arrivals_2026-11-21.json").read_text(encoding="utf-8"))
    assert set(entries) == {"spacr.measure.measure_colocalisation_otsu"}
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.parameters == {"labels", "image"}
        assert item.required_parameters == {"labels", "image"}
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_cytoskeleton_1008c_callables(callables):
    """Bind the exact per-cell skeleton arrival before projecting historical pins."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "1008c_cytoskeleton_api_arrivals_2026-11-21.json").read_text(encoding="utf-8"))
    assert set(entries) == {"spacr.measure.measure_cytoskeleton"}
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters == {
            "labels", "image", "channels", "channel_names", "feature_definitions"}
        assert item.required_parameters == {"labels", "image"}
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_ome_zarr_convert_985_callables(callables):
    """Check the public callables of item 985 (the OME-Zarr converter, spacr.ome_zarr_convert) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "985_ome_zarr_convert_api_arrivals_2026-11-19.json").read_text(encoding="utf-8"))
    assert set(entries) == {"spacr.ome_zarr_convert", "spacr.ome_zarr_convert.convert_project"}
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == {"spacr.ome_zarr_convert.convert_project"}
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_ops_maxproj_992_callables(callables):
    """Check the public callables of item 992 (max-projection clustering, spacr.ops_maxproj) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "992_ops_maxproj_api_arrivals_2026-11-20.json").read_text(encoding="utf-8"))
    names = ("calibrate_view", "cell_bins", "cluster_maxproj_phase", "label_clusters_by_view",
             "max_null_pvalues", "max_projection", "maxproj_scores", "pair_bins", "permuted_rows",
             "projected_graph", "projected_rows_graph", "read_views", "view_similarity")
    assert set(entries) == {"spacr.ops_maxproj"} | {f"spacr.ops_maxproj.{n}" for n in names}
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == {f"spacr.ops_maxproj.{n}" for n in names}
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_ops_cell_cycle_990_callables(callables):
    """Check the public callables of item 990 (the OPS cell-cycle option, spacr.ops_cell_cycle) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "990_ops_cell_cycle_api_arrivals_2026-11-21.json").read_text(encoding="utf-8"))
    from tests.test_ops_cell_cycle_queue_990 import _current_queue_api

    entries = _current_queue_api(entries)
    from tests.test_ops_cell_cycle_queue_990 import _current_inherited_module_api
    from tests.test_ops_cell_cycle_followup_990 import _current_followup_api

    entries = _current_followup_api(_current_inherited_module_api(entries))
    names = ('build_label_queue', 'collapse_stage', 'collect_label_queue', 'failed_stages', 'final_stages', 'fine_tune', 'finish_label_job', 'load_cell_cycle_checkpoint', 'open_label_job', 'predict_stages', 'read_cell_cycle_labels', 'run_cell_cycle_phase', 'save_cell_cycle_checkpoint', 'screen_collapses', 'self_checks', 'track_label_job', 'train_cell_cycle_model', 'verified_stages', 'write_label_queue')
    assert set(entries) == {"spacr.ops_cell_cycle"} | {f"spacr.ops_cell_cycle.{n}" for n in names}
    from tests.api_docs_successor_hooks import _current_api_docs_2026_12_25
    entries = _current_api_docs_2026_12_25(entries)
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == {f"spacr.ops_cell_cycle.{n}" for n in names}
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_ops_flatfield_channel_fit_1006_callables(callables):
    """Check the public callables of item 1006 (per-channel OPS flat-field fits) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "1006_ops_flatfield_channel_fit_api_arrivals_2026-11-21.json").read_text(encoding="utf-8"))
    names = ('complete_pending_flat', 'field_object_means', 'flat_peak', 'mark_pending')
    assert set(entries) == {f"spacr.ops_flatfield.{n}" for n in names}
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_ops_power_sim_968_callables(callables):
    """Check the public callables of item 968 (the OPS power simulation) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "968_ops_power_sim_api_arrivals_2026-11-17.json").read_text(encoding="utf-8"))
    from tests.api_docs_successor_hooks import _current_api_docs_2026_12_25
    entries = _current_api_docs_2026_12_25(entries)
    assert len(entries) == 11
    assert all(symbol.split(".")[:2] == ["spacr", "power_ops"] for symbol in entries)
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert len(found) == 10
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_cpg_measure_998_callables(callables):
    """Check the public callables of item 998 (PERISCOPE painting features in the mask frame) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "998_cpg_measure_api_arrivals_2026-11-20.json").read_text(encoding="utf-8"))
    from tests.api_docs_successor_hooks import _current_api_docs_2026_12_25
    entries = _current_api_docs_2026_12_25(entries)
    assert len(entries) == 9 and "spacr.cpg_measure" in entries
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys() - {"spacr.cpg_measure"}
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_feature_screen_964_callables(callables):
    """Check the public callable of item 964 (the feature-information screen) against its source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "964_ops_feature_screen_api_arrivals_2026-11-17.json").read_text(encoding="utf-8"))
    assert set(entries) == {"spacr.ops_feature_info", "spacr.ops_feature_info.screen"}
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == {"spacr.ops_feature_info.screen"}
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_measure_ops_features_934_callables(callables):
    """Check the public callables of item 934 (OPS measurement features in Measure) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "934_measure_ops_features_api_arrivals_2026-11-13.json").read_text(encoding="utf-8"))
    assert set(entries) == {
        "spacr.measure.check_gpu_measurement",
        "spacr.measure.measure_channel_pair_pearson",
        "spacr.measure.measure_mass_displacement",
    }
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_run_progress_938_callables(callables):
    """Check the public callables of item 938 (run progress with percent done and time left) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "938_run_progress_api_arrivals_2026-11-13.json").read_text(encoding="utf-8"))
    assert len(entries) == 20
    assert all(symbol == "spacr.qt.run_progress"
               or symbol.startswith("spacr.qt.run_progress.")
               or symbol == "spacr.qt.bridge.RunHandle.seconds_left"
               for symbol in entries)
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert len(found) == 16
    for symbol, item in found.items():
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_bmc_paper_remaining_callables(callables):
    """Check the public callables that finish BMC paper items 890, 891, 916 and 917 against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "890_917_bmc_paper_remaining_api_arrivals_2026-11-12.json").read_text(encoding="utf-8"))
    assert set(entries) == {
        "spacr.gene_measurement_compare.power_profile_rows",
        "spacr.gene_measurement_compare.power_retrieval",
        "spacr.ops_clusters.published_clusters",
        "spacr.ops_clusters.published_record",
        "spacr.ops_clusters.score_published",
    }
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_measure_profile_family_callables(callables):
    """Check the public profiling measurement families of spacr.measure against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "measure_profile_families_api_arrivals_2026-11-12.json").read_text(encoding="utf-8"))
    assert set(entries) == {f"spacr.measure.{name}" for name in (
        "measure_colocalisation", "measure_colocalisation_extra",
        "measure_costes", "measure_edge_intensity", "measure_gabor", "measure_granularity",
        "measure_intensity_moments", "measure_lbp", "measure_neighbours",
        "measure_outside", "measure_periphery", "measure_profile_features",
        "measure_radial_distribution", "measure_shape_extended",
        "measure_texture", "profile_feature_families")}
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.exposure == "autoapi"
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_paper_remaining_910_899_callables(callables):
    """Check the public callables that finish items 910 and 899 (the Prism reference reader and Measure's own translocation readout) against their source."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "910_899_paper_remaining_api_arrivals_2026-11-12.json").read_text(encoding="utf-8"))
    assert set(entries) == {
        "spacr.host_pathogen.pzfx_reference_curve",
        "spacr.host_pathogen.pzfx_tables",
        "spacr.host_pathogen.translocation_measured_cells",
    }
    found = {item.symbol: item for item in callables if item.symbol in entries}
    assert found.keys() == entries.keys()
    for symbol, item in found.items():
        assert item.parameters == item.accepted_documented_parameters
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert item.docstring == entries[symbol]
    return [item for item in callables if item.symbol not in entries]


def _validated_733_easy_mode_callables(callables):
    """Check the exact four executable Easy mode boundaries before historical replay."""
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    entries = json.loads((root / "tests/data/release_contracts"
        / "733_easy_mode_api_arrivals_2026_10_26.json").read_text(encoding="utf-8"))
    body_hashes = {'get_easy_mode': '5a9bcc1d2dbf9a15e8877f837d9d7d2499252c0706c3c22412050b9a73c7ad96', 'set_easy_mode': 'f699c14863cd293e762ec67fe01873f96ba88090595a08890f732a90298f1b8f', 'get_easy_mode_dock': 'a19cac388a84d7b67033a5482fc605f248e50d42e952657a528faa46ff71c1db', 'set_easy_mode_dock': '65b4034959e5c3d6bacb35e519eb43aa8bc66066216912f27e457c1bcc90af1b'}
    expected_docs = {'spacr.qt.preferences.get_easy_mode': 'de468de74c3e4525f1fea9423f000dc379ba0784d7626b030fff6ea3783d064a', 'spacr.qt.preferences.get_easy_mode_dock': '472567d34a3903317a34a5d98152a923cb4d29a4ab1e0133ad4f306149d0b578', 'spacr.qt.preferences.set_easy_mode': '3a86b22794bca1c940fe057dcebabefb375648d0da643c45330d6171fc776c51', 'spacr.qt.preferences.set_easy_mode_dock': '7b9ddcc231fc2de7c167d98bb8a180e2b1f413ada6d5e3a7a7d7f2b9289cc686'}
    assert entries.keys() == expected_docs.keys()
    assert {key: hashlib.sha256(body.encode()).hexdigest()
            for key, body in entries.items()} == expected_docs
    from tests.test_documentation_i18n import _current_733_easy_mode_api
    entries = _current_733_easy_mode_api(entries)
    body_hashes = {**body_hashes, "get_easy_mode": "c83cc2c352503b7b7dcc1c09a8ca80541e259943a9012d393ba632d71fec39bd",
                   "set_easy_mode": "e58c92b2de27396c28ab2af6e5f5370c21da296aede0eb8834120e0c00394723",
                   "get_easy_mode_dock": "6996d843fbc2ccc2bc58c6ce3d0506472137230b89f8c5048d4fdce36b87cb4b",
                   "set_easy_mode_dock": "753b88ce2b9e15455d79ddc9472a272e1a99fdb725b30f52da17412bc303f7c8"}
    tree = ast.parse((root / "spacr/qt/preferences.py").read_text(encoding="utf-8"))
    declarations = {node.name: node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name in body_hashes}
    assert declarations.keys() == body_hashes.keys()
    by_symbol = {item.symbol: item for item in callables}
    for name, body_hash in body_hashes.items():
        symbol = "spacr.qt.preferences." + name
        item = by_symbol[symbol]
        parameters = {"on"} if name.startswith("set_") else set()
        assert item.parameters == item.accepted_documented_parameters == parameters
        assert item.required_parameters == parameters
        assert item.category == "function" and item.exposure == "autoapi"
        assert item.variant_count == 1
        assert item.docless_variant_count == item.constructor_prose_variant_count == 0
        assert not item.accepts_arbitrary_keywords
        assert item.docstring == entries[symbol]
        assert _documented_parameter_names(item.docstring) == parameters
        declaration = declarations[name]
        assert _clean_doc(declaration) == entries[symbol]
        assert hashlib.sha256(_portable_boundary_ast_dump(declaration).encode()).hexdigest() == body_hash
        assert not declaration.decorator_list
        assert not declaration.args.posonlyargs and not declaration.args.defaults
        assert not declaration.args.kwonlyargs and not declaration.args.kw_defaults
        assert not declaration.args.vararg and not declaration.args.kwarg
        assert [argument.arg for argument in declaration.args.args] == sorted(parameters)
        if parameters:
            assert isinstance(declaration.args.args[0].annotation, ast.Name)
            assert declaration.args.args[0].annotation.id == "bool"
            assert isinstance(declaration.returns, ast.Constant) and declaration.returns.value is None
        else:
            assert isinstance(declaration.returns, ast.Name) and declaration.returns.id == "bool"
    return callables


def test_public_callable_inventory_is_source_derived_not_docstring_derived():
    """Freeze the whole boundary and every source-owned parameter name.

    The inventory includes examples with no docstring and no ``:param``
    field.  Removing documentation therefore cannot remove the callable from
    this test's denominator.  The signature digest also catches a required
    parameter becoming optional (or the reverse) without changing counts.
    """
    from tests.test_graphstyle_api_contract import _validated_graphstyle_callables

    before_modules = set(sys.modules)
    callables = _validated_prior_scn_callables(
        _validated_prior_plaque_callables(
            _validated_prior_radius_callables(
                _validated_prior_worker_callables(
                    _validated_graphstyle_callables(list(_public_callables())), replay_dialog_signature=True))))
    from tests.omezarr_native_api_hooks import _validated_omezarr_native_arrivals
    callables = _validated_omezarr_native_arrivals(callables)
    from tests.test_ops_fdr_never_1014 import _validated_never_arrivals
    callables = _validated_never_arrivals(callables)
    from tests.test_ops_neighbour_sources_1013 import _validated_neighbour_arrivals
    callables = _validated_neighbour_arrivals(callables)
    from tests.phtables_store_api_hooks import _validated_phtables_store_arrivals
    callables = _validated_phtables_store_arrivals(callables)
    from tests.store_hardening_s0_api_hooks import _validated_s0_arrivals
    callables = _validated_s0_arrivals(callables)
    from tests.store_edit_log_s5_api_hooks import _validated_s5_arrivals
    callables = _validated_s5_arrivals(callables)
    from tests.cropstore_rule43_api_hooks import _validated_cropstore_rule43_arrivals
    callables = _validated_cropstore_rule43_arrivals(callables)
    from tests.complex_shap_api_hooks import _validated_complex_shap_arrivals
    callables = _validated_complex_shap_arrivals(callables)
    from tests.store_read_side_s6_api_hooks import _validated_s6_arrivals
    callables = _validated_s6_arrivals(callables)
    from tests.l3_api_hooks import _validated_l3_arrivals
    callables = _validated_l3_arrivals(callables)
    from tests.l4_api_hooks import _validated_l4_arrivals
    callables = _validated_l4_arrivals(callables)
    from tests.merge_1017_api_hooks import _validated_1017_arrivals
    callables = _validated_1017_arrivals(callables)
    from tests.genotype_1023_api_hooks import _validated_1023_arrivals
    callables = _validated_1023_arrivals(callables)
    from tests.l5_api_hooks import _validated_l5_arrivals
    callables = _validated_l5_arrivals(callables)
    from tests.api_docs_successor_hooks import _validated_arrivals_api_docs_2026_12_25
    callables = _validated_arrivals_api_docs_2026_12_25(callables, _documentation_public_docstrings())
    callables = _validated_prior_708_callables(
        _validated_prior_699_callables(_validated_prior_701_callables(callables)))
    callables = _validated_prior_example_background_callables(callables)
    callables = _validated_prior_152_callables(callables)
    callables = _validated_prior_weighted_preview_callables(callables)
    callables = _validated_calibrated_batch_inventory(callables)
    callables = _validated_signed_cell_measurement_arrival(callables)
    callables = _validated_733_easy_mode_callables(callables)
    callables = _validated_ops_phenotype_path_callables(callables)
    callables = _validated_recruitment_confounders_callables(callables)
    callables = _validated_assay_panels_callables(callables)
    callables = _validated_embed_store_callables(callables)
    callables = _validated_moa_profiles_callables(callables)
    callables = _validated_per_cell_export_callables(callables)
    callables = _validated_division_analysis_callables(callables)
    callables = _validated_ops_ownership_flatfield_funk_callables(callables)
    callables = _validated_ops_tvn_clusters_mitotic_callables(callables)
    callables = _validated_public_datasets_callables(callables)
    callables = _validated_published_reference_callables(callables)
    callables = _validated_865_866_budding_prediction_callables(callables)
    callables = _validated_moa_benchmark_callables(callables)
    callables = _validated_bmc_paper_items_callables(callables)
    callables = _validated_bmc_paper_items_2_callables(callables)
    callables = _validated_bmc_paper_items_3_callables(callables)
    callables = _validated_bmc_paper_items_4_callables(callables)
    callables = _validated_annotate_jump_callables(callables)
    callables = _validated_png_list_annotation_callables(callables)
    callables = _validated_gate_editor_png_list_callables(callables)
    callables = _validated_bmc_paper_remaining_callables(callables)
    callables = _validated_measure_profile_family_callables(callables)
    callables = _validated_paper_remaining_910_899_callables(callables)
    callables = _validated_consensus_bench_928_929_callables(callables)
    callables = _validated_tile_affine_930_callables(callables)
    callables = _validated_nuclear_flatfield_933_callables(callables)
    callables = _validated_threshold_auto_939_callables(callables)
    callables = _validated_aggregation_defaults_937_callables(callables)
    callables = _validated_stitch_core_936_940_callables(callables)
    callables = _validated_measure_ops_features_934_callables(callables)
    callables = _validated_hybrid_profile_stage3_callables(callables)
    callables = _validated_mask_vram_945_callables(callables)
    callables = _validated_run_progress_938_callables(callables)
    callables = _validated_optional_families_941_callables(callables)
    callables = _validated_autotune_942_callables(callables)
    callables = _validated_fdr_calibration_949_callables(callables)
    callables = _validated_fdr_sweep_955_callables(callables)
    callables = _validated_point_mode_957_callables(callables)
    callables = _validated_pairs_consensus_948_callables(callables)
    callables = _validated_r2_nuclei_965_callables(callables)
    callables = _validated_ops_settings_layout_969_callables(callables)
    callables = _validated_figprefs_callables(callables)
    callables = _validated_figstyle_callables(callables)
    callables = _validated_voyager3_973_callables(callables)
    callables = _validated_field_cache_callables(callables)
    callables = _validated_ops_power_sim_968_callables(callables)
    callables = _validated_spacr_store_974_callables(callables)
    callables = _validated_feature_screen_964_callables(callables)
    callables = _validated_codex_issues_1119_callables(callables)
    callables = _validated_ome_zarr_983_callables(callables)
    callables = _validated_ome_zarr_convert_985_callables(callables)
    callables = _validated_ops_maxproj_992_callables(callables)
    callables = _validated_ops_cell_cycle_990_callables(callables)
    callables = _validated_ops_flatfield_channel_fit_1006_callables(callables)
    callables = _validated_cpg_measure_998_callables(callables)
    callables = _validated_ome_zarr_ngff06_1007_callables(callables)
    callables = _validated_measure_blocks_1008a_callables(callables)
    callables = _validated_ome_zarr_registration_1007c_callables(callables)
    callables = _validated_colocalisation_otsu_1008b_callables(callables)
    callables = _validated_cytoskeleton_1008c_callables(callables)
    callables = _validated_ome_zarr_upgrade_1007b_callables(callables)
    help_event_symbol = "spacr.qt.help_search.HelpSearchField.event"
    help_events = [item for item in callables if item.symbol == help_event_symbol]
    assert len(help_events) == 1
    help_event = help_events[0]
    assert help_event.category == "method" and help_event.exposure == "autoapi"
    assert help_event.parameters == help_event.required_parameters == {"event"}
    assert help_event.accepted_documented_parameters == {"event"}
    assert help_event.variant_count == 1 and help_event.docless_variant_count == 0
    assert not help_event.accepts_arbitrary_keywords
    assert help_event.docstring == (
        "Keep Escape in this field before window shortcuts handle it.\n\n"
        ":param event: the incoming Qt event.\n"
        ":returns: Whether the event was handled."
    )
    callables = [item for item in callables if item.symbol != help_event_symbol]
    import json
    indexed_sources = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "441_indexed_scanr_import_api_arrivals_2026-10-28.json").read_text(encoding="utf-8"))
    indexed_parameters = {
        "spacr.qt.screens.foreign.ForeignScreen.metadata_well_map": set(),
        "spacr.qt.screens.foreign.ForeignScreen.set_metadata_well_map": {"path"},
    }
    assert indexed_sources.keys() == indexed_parameters.keys()
    indexed_signatures = {
        "metadata_well_map": ("self", "str"),
        "set_metadata_well_map": ("self, path: str", "None"),
    }
    foreign_tree = ast.parse((pathlib.Path(__file__).resolve().parents[1]
        / "spacr/qt/screens/foreign.py").read_text(encoding="utf-8"))
    foreign_class = next(node for node in foreign_tree.body
                         if isinstance(node, ast.ClassDef) and node.name == "ForeignScreen")
    for name, (arguments, result) in indexed_signatures.items():
        declaration = next(node for node in foreign_class.body
                           if isinstance(node, ast.FunctionDef) and node.name == name)
        assert ast.unparse(declaration.args) == arguments
        assert ast.unparse(declaration.returns) == result
    indexed_callables = [item for item in callables if item.symbol in indexed_sources]
    assert len(indexed_callables) == 2
    for item in indexed_callables:
        assert item.category == "method" and item.exposure == "autoapi"
        assert item.parameters == item.required_parameters == indexed_parameters[item.symbol]
        assert item.accepted_documented_parameters == indexed_parameters[item.symbol]
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert not item.accepts_arbitrary_keywords
        assert item.docstring == indexed_sources[item.symbol]
    callables = [item for item in callables if item.symbol not in indexed_sources]
    indexed_optional_parameters = {
        'spacr.qt.screens.model_zoo.ModelZooScreen.scan': (
            'spacr/qt/screens/model_zoo.py', 'scan', 'refresh_bioimageio', 'method',
            {'refresh_bioimageio', 'folder', 'include_catalogue'}, set(),
            {'refresh_bioimageio', 'folder', 'include_catalogue'},
            'self, folder: Optional[str]=None, include_catalogue: bool=True, *, refresh_bioimageio: bool=True',
            '7eeec53472e638e48c34500510ed929a8fd067e9b453795b794c0e438c0acee7'),
        'spacr.foreign.plan_import': (
            'spacr/foreign.py', 'plan_import', 'metadata_well_map', 'function',
            {'custom_regex', 'mask_suffixes', 'measurements', 'metadata_type', 'um_per_px', 'measurement_object', 'on_conflict', 'label_key', 'measurement_table', 'z_handling', 'layout', 'column_maps', 'plate_naming', 'verify_labels', 'image_key', 'allow_spacr_targets', 'metadata_well_map', 'mask_layout', 'masks', 'prefix', 'images'}, {'measurements', 'masks', 'images'},
            {'custom_regex', 'z_handling', 'layout', 'column_maps', 'mask_suffixes', 'measurements', 'metadata_type', 'um_per_px', 'measurement_object', 'image_key', 'allow_spacr_targets', 'on_conflict', 'verify_labels', 'metadata_well_map', 'mask_layout', 'masks', 'images', 'label_key', 'plate_naming', 'measurement_table', 'prefix'},
            "images: str, masks: Union[str, TMapping[str, str], Sequence[Any], None], measurements: Union[str, 'pd.DataFrame'], *, layout: str='auto', z_handling: str=cv.Z_MAX, plate_naming: str='index', mask_layout: Optional[str]=None, mask_suffixes: Optional[Sequence[str]]=None, measurement_table: Optional[str]=None, measurement_object: Optional[str]=None, image_key: Optional[str]=None, label_key: Optional[str]=None, column_maps: Optional[Sequence[ColumnMap]]=None, um_per_px: Optional[float]=None, on_conflict: str='refuse', allow_spacr_targets: bool=False, prefix: str=FOREIGN_PREFIX, verify_labels: bool=True, metadata_type: Optional[str]=None, custom_regex: Optional[str]=None, metadata_well_map: Optional[str]=None",
            '44f6022eba12fbdee6e93288ef2e4a7601389478cb75ea8804c0234b71dd0a83'),
    }
    optional_callables = [item for item in callables
                          if item.symbol in indexed_optional_parameters]
    assert len(optional_callables) == 2
    for item in optional_callables:
        relative, name, added, category, parameters, required, documented, signature, digest = (
            indexed_optional_parameters[item.symbol])
        assert item.category == category and item.exposure == "autoapi"
        assert item.parameters == parameters and item.required_parameters == required
        assert item.accepted_documented_parameters == documented
        assert added in parameters & documented and added not in required
        assert item.variant_count == 1 and item.docless_variant_count == 0
        assert not item.accepts_arbitrary_keywords
        assert hashlib.sha256(item.docstring.encode()).hexdigest() == digest
        tree = ast.parse((pathlib.Path(__file__).resolve().parents[1] / relative).read_text(encoding="utf-8"))
        declarations = [node for node in ast.walk(tree)
                        if isinstance(node, ast.FunctionDef) and node.name == name]
        assert len(declarations) == 1
        assert ast.unparse(declarations[0].args) == signature
    callables = [replace(item,
                         parameters=item.parameters - {indexed_optional_parameters[item.symbol][2]},
                         accepted_documented_parameters=(item.accepted_documented_parameters
                             - {indexed_optional_parameters[item.symbol][2]}))
                 if item.symbol in indexed_optional_parameters else item for item in callables]
    imported_package_modules = {
        name for name in set(sys.modules) - before_modules
        if name == "spacr" or name.startswith("spacr.")
    }
    assert not imported_package_modules
    by_symbol = {item.symbol: item for item in callables}

    # Item 662 adds four named functions. Check their complete source boundary
    # separately, then reproduce every previous inventory pin and digest.
    yolo_parameters = {
        "yolo_box_lines": ({"boxes", "width", "height"}, {"boxes", "width", "height"}),
        "save_yolo_boxes": ({"folder", "filename", "image_shape", "boxes", "classes", "expected_source_sha256"},
                            {"folder", "filename", "image_shape", "boxes", "classes"}),
        "load_yolo_boxes": ({"folder", "filename", "image_shape"}, {"folder", "filename", "image_shape"}),
        "export_yolo_boxes": ({"path", "boxes", "image_shape", "classes"},
                              {"path", "boxes", "image_shape", "classes"}),
    }
    yolo_symbols = {"spacr.qt.mask_engine." + name for name in yolo_parameters}
    assert len(yolo_symbols) == 4
    assert yolo_symbols <= by_symbol.keys()
    for name, (parameters, required) in yolo_parameters.items():
        item = by_symbol["spacr.qt.mask_engine." + name]
        assert item.category == "function"
        assert item.exposure == "autoapi"
        assert item.variant_count == 1
        assert item.docless_variant_count == 0
        assert item.parameters == parameters
        assert item.required_parameters == required
    callables = [item for item in callables if item.symbol not in yolo_symbols]
    by_symbol = {item.symbol: item for item in callables}

    # NightTheme adds only optional sound_key. Its complete source contract
    # is checked before reconstructing the original six-field boundary row.
    # The full inverse digest is archived in the 2026-10-06 API receipt.
    theme_symbol = "spacr.qt.night_themes.NightTheme"
    theme = by_symbol[theme_symbol]
    required_theme_fields = {
        "ambient", "ambient_palette", "description", "key", "label", "palette",
    }
    assert theme.category == "dataclass_constructor"
    assert theme.exposure == "autoapi"
    assert theme.variant_count == 1 and theme.docless_variant_count == 0
    assert theme.parameters == required_theme_fields | {"sound_key"}
    assert theme.required_parameters == required_theme_fields
    assert theme.accepted_documented_parameters == theme.parameters
    callables = [
        replace(item, parameters=item.parameters - {"sound_key"},
                    accepted_documented_parameters=(
                        item.accepted_documented_parameters - {"sound_key"}))
        if item.symbol == theme_symbol else item for item in callables
    ]
    by_symbol = {item.symbol: item for item in callables}

    # Startup readiness adds one optional callback without changing the
    # previous watch_interactive signature or any other public callable.
    readiness_symbol = "spacr.qt.timing.watch_interactive"
    readiness = by_symbol[readiness_symbol]
    previous_readiness_fields = {
        "widget", "name", "detail", "started_at", "budget_s",
    }
    assert readiness.category == "function"
    assert readiness.exposure == "autoapi"
    assert readiness.variant_count == 1 and readiness.docless_variant_count == 0
    assert readiness.parameters == previous_readiness_fields | {"on_ready"}
    assert readiness.required_parameters == {"widget", "name"}
    assert readiness.accepted_documented_parameters == readiness.parameters
    callables = [
        replace(item, parameters=item.parameters - {"on_ready"},
                accepted_documented_parameters=(
                    item.accepted_documented_parameters - {"on_ready"}))
        if item.symbol == readiness_symbol else item for item in callables
    ]
    by_symbol = {item.symbol: item for item in callables}

    cell_dino_fields = {
        "cell_dino_factory", "checkpoint_path", "checkpoint_sha256",
        "input_transform", "input_mean", "input_std", "input_size",
        "pixel_size_um",
    }
    spec_symbol = "spacr.embeddings.EmbeddingSpec"
    spec = by_symbol[spec_symbol]
    assert spec.category == "dataclass_constructor"
    assert spec.exposure == "autoapi"
    assert spec.variant_count == 1 and spec.docless_variant_count == 0
    assert spec.parameters == {
        "backbone", "channel_policy", "channels", "batch_size", "device",
        "normalize", "channel_scale", "precision",
    } | cell_dino_fields
    assert spec.required_parameters == set()
    assert cell_dino_fields <= spec.accepted_documented_parameters
    callables = [
        replace(item, parameters=item.parameters - cell_dino_fields,
                accepted_documented_parameters=(
                    item.accepted_documented_parameters - cell_dino_fields))
        if item.symbol == spec_symbol else item for item in callables
    ]
    by_symbol = {item.symbol: item for item in callables}

    # 8,453 -> 8,462 on 2026-09-07, +9/-0, and the tree was FROZEN at that
    # number by agreement while the localization catalogs regenerated. The
    # nine are the other session's spacr/infection.py (5 public functions)
    # and spacr/suggest.py (4): +8 functions and +1 dataclass constructor.
    # 8,462 -> 8,463 on 2026-09-08, +1/-0: RegexEditorDialog.resizeEvent,
    # which is why `method` moves and no other category does.
    # 8,463 -> 8,465 the same day, +2/-0, and both are one export:
    # `spacr.image_import.ImportResult` joined `__all__` beside the sibling
    # types that were already there. `apply_import` RETURNS it, and being
    # unexported it was undocumented -- so Sphinx could not resolve the bare
    # `ImportResult` in that signature against its own module and matched
    # `spacr.foreign` and `spacr.omero` instead. The two callables are the
    # dataclass constructor and its `summary`, which is why
    # `dataclass_constructor` and `method` each move by one.
    # 8,465 -> 8,459 on 2026-09-09: the six space accessors retired under
    # instruction 364, for a theme nothing could select.
    # 8,459 -> 8,508 on 2026-09-10, +49. The same OPS surface the
    # documented-symbol count decomposes below, less the entries that
    # are modules and attributes rather than callables.
    # 8,508 -> 8,498, -10. Ten of the twelve withdrawn entries are
    # CALLABLES -- the two module-level helpers, TourPilot and its four
    # members, and three of layout_policy's four functions; the modules
    # themselves are not callables and do not count here.
    # 8,498 -> 8,535 on 2026-09-11, +37 against a documented surface that
    # grew by 45. The difference is the eight entries that are not
    # callables: the four new modules' own docstrings (bystanders,
    # embeddings, ops_compose, point_patterns) and four dataclass
    # attributes. Same review as the +45 decomposed below.
    # 8,535 -> 8,582 on 2026-09-11, +47/-0, against a documented surface
    # that grew by 55. The difference is the eight entries that are not
    # callables: the three new modules' own docstrings (ops_objects,
    # ops_sample, ops_store), the Embeddings screen module, and four
    # dataclass attributes. Measured by diffing the symbol lists at
    # 7eb18402f and here rather than by subtracting counts. By module:
    #
    #    13  qt.widgets.dose_response  387     2  spacr.embeddings      386
    #     9  spacr.ops_objects         372     1  spacr.scorecard       370
    #     8  qt.screens.embeddings     386     1  spacr.qt.theme        380
    #     6  spacr.ops_store           372     1  spacr.qt.app          380
    #     6  spacr.ops_sample          372
    #    +1 spacr.qt.theme           380   set_a_sheeted_widgets_own_rule,
    #                                      merged after the count above was
    #                                      first taken. Re-measured rather
    #                                      than pre-written: a ratchet is a
    #                                      measurement of the tree, so
    #                                      whoever merges second re-runs it.
    # 8,584 -> 8,585 on 2026-09-12, +1/-0, and the one is
    # `spacr.infection.border_rules_agree`. Measured from the diff of
    # `spacr/` since the pin rather than by subtracting counts: three
    # commits touched the package and between them added exactly two
    # top-level defs, of which `_setting` is private. The same symbol is
    # what staled the API catalogs and the other two ratchets -- it landed
    # with 377 AFTER the catalogs were built, which is the mid-batch
    # arrival 288's rule exists to prevent.
    # 8,585 -> 8,587 on 2026-09-12, +2/-0: 364's migration adds two public
    # resolvers, `spacr.object_roles.split_role_setting` and
    # `spacr.settings.surviving_setting_name`. Both are module-level
    # functions, which is why every bucket below moves by the same two.
    # 8,587 -> 8,588 with 391's `withdrawn_setting_reason`. The parameter
    # total below FALLS in the same change, which is the shape worth
    # noticing: `spacr.utils.merge_split_objects` lost five relative
    # settings and gained one absolute threshold, so the surface grew by a
    # callable while shrinking by three parameters.
    # 8,588 -> 8,651 on 2026-09-13, +63 and nothing removed. Every one of
    # the 63 is Map Barcodes (c753b7de7), which is worth stating because the module
    # breakdown looks at first like four separate changes:
    #
    #     25  spacr.barcode_search      the new module: 5 dataclass
    #                                   constructors, 8 methods, 12 functions
    #     20  spacr.qt.screens          map_barcodes.BarcodeSearchPanel and
    #                                   its plan/card/install helpers
    #     11  spacr.qt.widgets          read_view.ReadView, ReadRow,
    #                                   BarcodeSpan and barcode_colours
    #      7  spacr.settings            BarcodeEntry, BarcodeSet and
    #                                   barcode_set_from_settings
    #
    # Measured by diffing the symbol set against 5a2825f67, not by
    # subtracting totals: a +63 that was really +64/-1 would read the same
    # from the total alone, and this test exists to catch exactly that.
    # 2026-09-14: 8,651 -> 8,696. Set-differenced against 49c1189f7 rather
    # than subtracted: +45 / -0, every arrival attributable -- 29
    # spacr.curation_queue and 7 spacr.cli_make_masks (396, both new
    # modules), 5 spacr.graph_types and 2 spacr.style_base (293 and 291),
    # 2 under spacr.qt. A +45 that was really +46/-1 reads identically from
    # the total, which is what this measurement style exists to catch.
    # 2026-09-15: 8,696 -> 8,697, +1 / -0: `spacr.graph_types.mark_to_start_on`
    # (293), a module-level function, so `function` and `autoapi` move by the
    # same one below and no other bucket does. Its sibling in `spacr.ml` was
    # public for four commits of the same batch and went private
    # (`_qc_graph_type_and_note`) before this was measured, so it never
    # reached a pin. PROVED BY SUBTRACTION: the inventory with that one symbol
    # dropped returns 8,696 and every category, exposure and variant bucket
    # below at its previous value.
    # 2026-09-15, 372 PART 14-M, measured against nightly 3f27b926a by
    # differencing the inventory LINES, not by subtracting counts: +6 / -0
    # arrivals (spacr.ops_cycles.AlignedField and align_field,
    # spacr.ops_engine.run_ops, spacr.ops_phenotype.phenotype_centres,
    # spacr.ops_sbs.attribute_reads and assign_reads_to_objects) and four
    # changed signatures (WellLayout, round_well_layout,
    # phenotype_site_map, call_reads). The same move took c3f562c4f's
    # 8,696 to 8,702 before the rebase.
    # 8,703 -> 8,684 on 2026-09-15, +0 / -19 by differencing the inventory
    # LINES against the switch commit: the old OPS engine was deleted, taking the 16
    # callables of the old engine's module and the three stitcher defaults in
    # `spacr.settings` that nothing called. No line was added or changed.
    # 2026-09-15: 8,684 -> 8,685, +1 / -0 by set difference against
    # origin/nightly df1216b3f: `spacr.barcode_search.SearchThresholds`, the frozen
    # dataclass a barcode search judges by -- public because
    # `search_barcodes(thresholds=...)` takes one. Six other callables from
    # the same batch were made private BEFORE this was measured, because
    # nothing outside the package calls them: graph_spec's `_kind_and_note`
    # and `GraphSpec._kind_note`, settings' three barcode-reference helpers,
    # and the live search's `_watch_the_form`. `stream_dataset.coordinate_column`
    # and `.settings_for_method` stay public here as wrappers over the private
    # `_stream_selection`, so neither left this inventory. Per bucket, only
    # `dataclass_constructor`, `autoapi` and the one-variant count move, each
    # by one.
    # 8,685 -> 8,698 on 2026-09-15, +13 / -0 by differencing the inventory
    # LINES against nightly dca970671: 412's seven module-level functions in
    # spacr.qt.make_masks_demo, and 416's four functions in
    # spacr.install_cleanup (find_old_installs, remove_install,
    # run_update_sequence, start_update_helper) plus the InstallRecord and
    # RemovalReport dataclass constructors. PROVED BY SUBTRACTION: the
    # inventory without those 13 symbols returns 8,685, every category,
    # exposure, variant and parameter bucket below at its previous value,
    # and the digest 2494eb63... byte for byte. No existing line changed.
    # 2026-09-20, AND THE SAME DRIFT THE API EXTRACTOR'S PINS HAD. Every
    # number in this file was last set on 2026-09-15 and this file has been
    # failing ever since, so none of them could be checked while five days
    # of work landed. The surface growth is accounted for by module in
    # test_api_i18n_extractor.py's note of this date -- +412 / -2 against
    # origin/nightly df1216b3f, bucketed by module because 412 names are a
    # list nobody reads -- and today's own additions are on top of it:
    # spacr.object_classifier (item 449) and the infection report writer
    # (item 377).
    #
    # SAID PLAINLY BECAUSE IT MATTERS: these four numbers were RE-MEASURED,
    # not set-differenced one metric at a time. What that does and does not
    # establish: every delta is an INCREASE, so nothing was removed from
    # the public surface unnoticed, and the increase has the same cause as
    # the one the sibling file accounts for symbol by symbol. It does not
    # prove which individual symbol moved which of these four counts. A
    # reader who needs that should set-difference the metric they care
    # about rather than trust this paragraph.
    # 9,047 -> 9,239 on 2026-09-21, +192 / -0 by set difference against
    # 6ae5e1b36, where these numbers were last set; the inventory built
    # there reproduces every pin below byte for byte, digest included, so
    # nothing left the surface and no existing line changed. By module:
    # 71 qt.widgets.plaque_preview, 31 plaque_papers, 15 timeflows_model,
    # 12 qt.make_masks_datasets, 10 qt.ai.pty_sign_in, 8 qt.ops_stitch_demo,
    # 6 import_examples, 6 qt.screens.foreign, 5 qt.import_demo,
    # 4 qt.assay_examples, 4 qt.widgets.measurements_example,
    # 3 qt.widgets.plate_layout, 3 qt.widgets.preview_refresh, 2 each in
    # plaque, qt.screens.app_screen, qt.screens.experiment_design and
    # submodules, and one each in example_archives, qt.mask_engine,
    # timeflows_qc, qt.widgets.card, qt.screens.make_masks and
    # qt.screens.settings_model.
    # 474 adds OrganismScreen, OrganismDiagram and OrganismScreen.eventFilter.
    # The six ParaScape services, launcher, dialog constructor/three methods,
    # and two diagram methods add thirteen fully documented callables.
    # Subtracting these exact rows restores every prior count and digest;
    # features/data/411_external_app_api_2026-09-22.json preserves the audit.
    # 474: resizeEvent/changeEvent add two methods and two required event
    # parameters. Subtracting those exact rows restores 65b0ed4c, with no
    # new omission; see 411_stable_layout_api_2026-09-22.json.
    # 477 adds ImageRuler and seven methods: ten parameters, five required.
    # Subtracting those eight rows restores c2d382b1 exactly; required
    # omissions remain 2293. See 411_shared_ruler_api_2026-09-22.json.
    # 483/476 add 21 callables and preserve_ids on three existing functions.
    # Removing those rows/keywords restores 5ab6aa2a; omissions stay 2293.
    # Exact source deltas: 411_flowchart_secondary_inventory_2026-09-23.json.
    # 476 GUI adds 12 callables; six existing rows gain optional keywords.
    # Exact subtraction restores 52f55683; fill_holes closes one omission.
    # See 411_secondary_gui_inventory_2026-09-23.json.
    # Six Timeflows validation functions plus four optional keywords on the
    # trainer/CTC reader. Removing exactly those additions restores every
    # previous count and the 921b52b3 signature digest; see the dated receipt.
    # +10 image-quality/Host–Pathogen functions. Their exact subtraction
    # restores the prior digest in 411_english_publication_2026-09-23.json.
    # Classification decoding adds six callables and five optional loader
    # parameters. Exact baseline rows and subtraction proof are retained in
    # features/data/411_classification_api_2026-09-23.json.
    # The synthetic Host–Pathogen example adds four documented functions;
    # 411_host_pathogen_example_api_2026-09-23.json verifies their subtraction.
    # Exact source deltas and restored baseline: 411_callable_surface_delta_2026-09-24.json.
    # SaveFigureDialog.eventFilter and three optional Chain fields: exact
    # subtraction in 411_callable_final_inventory_2026-09-24.json.
    # Toggle wrapping: two methods and one optional constructor keyword.
    # Exact subtraction: 411_wrapping_toggle_inventory_2026-09-24.json.
    # Display-lifetime helper: exact subtraction in 411_screen_lifetime_inventory_2026-09-24.json.
    # 9,527 -> 9,635 on 2026-09-25, +109 / -1 by set difference against
    # af6d77376, whose inventory reproduces every pin below, digest included.
    # All from the implementation session (items 502-513), by module:
    # 31 qt.widgets.segmentation_views, 19 qt.widgets.eliding (ProgressLine),
    # 11 qt.widgets.plaque_preview, 10 qt.widgets.picture_export,
    # 8 qt.widgets.mask_comparison, 6 qt.tooltip_policy, 5 suggest (verdicts),
    # 4 each qt.preferences, qt.widgets.home (news) and qt.widgets.live_preview,
    # 3 qt.screens.annotate, 2 qt.screens.measure_inputs, 2 updater.
    # -1: plaque_preview.render_cellprob, now segmentation_views.render_cellprob.
    # 9,635 -> 9,645 on the same day after rebasing on nightly b84c3441c,
    # +10 / -0: psf_pipeline's apply_chain, chain_problems, prepare_chain and
    # processing_requested; detect_chain's chain_settings and setting_name;
    # model_install.SpotDetectorCombo with refresh and setCurrentText (475);
    # MakeMasksScreen.mask_settings.
    # 9,645 -> 9,692, +47 / -0 against b84c3441c on nightly 03a02c3b8:
    # 15 qt.dnd_handlers (Plaque/Cellpose folder handlers), 11 qt.mask_engine
    # and 11 make_masks (ObjectFilterList, item 511's filter list), 9
    # point_spread (optics inference), DropHandler.apply_all.
    # 9,692 -> 9,721 on 2026-09-25, item 523 (community training data),
    # measured after merging nightly b315c0342 (its 503/507/525/526 rows
    # were unpinned there): model_share's community_name, community_repo,
    # community_layout, conscience_for, community_readme,
    # ensure_community_repo, yolo_lines, seed_changes, write_contribution
    # and contribute; model_share_dialog's ConsentDialog,
    # community_consented, ask_community_consent and upload_with_own_login;
    # plaque_preview's ContributeDialog and its editors, seed_well_boxes and
    # PlaquePreviewPanel.contribute_training_data.
    # 9,721 -> 9,732 on 2026-09-25, item 528 (images and masks from Make
    # Masks): model_share's masks_dataset_target, pair_images_and_masks,
    # pairs_match and read_label_mask; model_share_dialog's
    # contribute_masks_tooltip and ContributeMasksDialog (constructor, use,
    # source, target, upload); MakeMasksScreen.contribute_images_and_masks.
    # +3 more with item 474: organisms.workflow, organism_screen.open_workflow
    # and OrganismScreen.open_workflow.
    # 9,735 -> 9,789 on 2026-09-26, +56 / -2 beyond those by set difference
    # against 4f6c58418 (nightly 88a0ee002): 34 from item 529 (live_zoom's
    # ColumnTextScale and its nine methods, font_size_rules,
    # install_column_text_scale, register_text_column, scaled_font_sheet;
    # preferences' get/set_dock_width and get/set_runtime_text_scale;
    # Dock.clamp_width, column_width, set_column_width; DockEdge and its
    # eight methods; ConsolePanel.apply_column_text_scale; SettingsSearchBar
    # sizeHint, minimumSizeHint, resizeEvent); 10 from item 18 (seven in
    # attribution, surrogate.importance_method_availability and
    # rank_feature_importance, ExplainCvPanel.importance_methods); 3 from
    # 533 (prerun's DiameterDialog, diameter_dialog, diameter_screen_of, less
    # diameter_panel and install_diameter_panel); 523's
    # MaskCuration.delete_object and model_share.central_contribute; 224's
    # permutation_qc.plot_residual_by_position and write_permutation_qc;
    # 511's mask_engine.object_filter_area_floor and parse_object_filters;
    # 356's SettingsWidgets.organelle_keys_to_spawn and
    # spawn_organelle_slots; 477's ImageRuler.calibrate_from_file.
    # 9,789 -> 9,807 on 2026-09-26, +18 / -0, item 545 (ROIs in and out):
    # mask_io's object_polygons, masks_to_geojson, geojson_to_masks,
    # masks_to_roiset, roiset_to_masks, rle_encode, rle_decode,
    # masks_to_coco, coco_image_names, coco_to_masks, roi_format, roi_suffix,
    # export_rois and import_rois; MakeMasksScreen's export_field_rois,
    # export_all_rois, import_field_rois and import_all_rois.
    # 9,807 -> 9,808 with item 588's mask_engine.fill_label_holes.
    # 9,808 -> 9,833 with item 570's hit scoring: sp_stats'
    # HitScoringError, mad, robust_z_scores, ssmd_unreplicated,
    # ssmd_replicated, MedianPolish and .fitted, median_polish, b_scores,
    # call_hits, screen_wells, ArrayedHitResult and .hits, .report,
    # score_screen, treatment_ssmd, hit_table, score_arrayed_screen,
    # hit_heatmap, write_hit_report; figures.plates.score_ramp;
    # ControlChartScreen.hit_options, rescore_hits, choose_hit_export and
    # export_hits.
    # 9,833 -> 9,837 with items 544 and 573 (blind scoring, analysis
    # lock): spacr.run_journal's start_blinding, unblind, lock_analysis and check_analysis_lock.
    # 9,837 -> 9,895 on 2026-09-28, +58 / -0, item 593 (consolidate folders,
    # sort into channels): the callables of spacr.folder_consolidation,
    # spacr.channel_sorting and spacr.qt.widgets.channel_sort_dialog.
    # 9,895 -> 9,906 on 2026-09-29, +11 / -0, item 600: classify_drop,
    # DropClassification's constructor, OrganizeForMeasureDialog's
    # constructor and its eight public methods.
    # 2026-10-01: +84 callable rows, 0 removals; tooltip APIs gained
    # immediate= and N625 adds annotation_columns plus optional per-column
    # ConditionPreview diagnostics. Exact before/after rows,
    # category counts and baseline digest are recorded in
    # features/data/615_public_api_delta_2026-10-01.json. The baseline digest
    # equals the previous pin; docless/required/ghost-parameter gates remain.
    # 2026-10-05: one function and six optional CpuParams fields, proved
    # against the prior digest in features/data/661_source_delta_2026-10-05.json.
    # 2026-10-10 item 684: +2/-0, MainWindow.snap_window and
    # AmbientWidget.set_click_ripples, both with documented parameters.
    # 9,993 -> 10,016 on 2026-10-10, +23 / -0, items 672/673: the callables of
    # tests/data/release_contracts/672_673_editable_volume_api_arrivals_2026-10-10.json
    # (EditableVolumeGate's constructor and methods, VolumeAnchor,
    # GateCanvas.volume_surface_at, VolumeMaskSession's constructor and
    # methods, load_volume_image_and_mask, save_volume_mask and
    # MakeMasksScreen.open_volume); properties and nested helpers are not
    # callables here.
    # 10,016 -> 10,026 on 2026-10-11, +10 / -0, item 690 (Make Masks on
    # TEM): the callables of
    # tests/data/release_contracts/690_tem_api_arrivals_2026-10-11.json --
    # spacr.io's read_dm, read_mrc, read_tem_image, tiff_pixel_size_nm,
    # image_pixel_size_nm and MissingTEMReader's constructor;
    # mask_engine.pixel_size_nm; make_masks_demo's tem_example_folder,
    # download_tem_example and load_the_tem_test_data.
    # 2026-10-11: items 685, 534 and 691 arrive through their dated API
    # contracts; removing exactly those symbols reproduces the pin.
    import json
    contract_arrivals = set()
    for contract in ("685_model_zoo_api_arrivals_2026-10-11.json",
                     "534_spatial_api_arrivals_2026-10-11.json",
                     "691_mitonet_api_arrivals_2026-10-11.json",
                     "692_three_d_mask_drawing_api_arrivals_2026-10-11.json",
                     "prefs_apply_api_arrivals_2026-10-12.json",
                     "655_accessibility_api_arrivals_2026-10-12.json",
                     "673_volume_in_container_api_arrivals_2026-10-12.json",
                     "693_export_settings_api_arrivals_2026-10-12.json",
                     "144_regression_response_api_arrivals_2026-10-12.json",
                     "694_startup_splash_api_arrivals_2026-10-12.json",
                     "695_startup_sequence_api_arrivals_2026-10-12.json",
                     "model_cards_api_arrivals_2026-10-12.json",
                     "mask_live_filter_debounce_api_arrivals_2026-10-13.json",
                     "console_warm_notice_glyphs_api_arrival_2026-10-13.json",
                     "quit_and_warmup_api_arrivals_2026-10-13.json",
                     "700_anonymous_reports_client_api_arrivals_2026-10-14.json",
                     "700_ai_summary_and_saved_answers_api_arrivals_2026-10-15.json",
                     "673_napari_true3d_api_arrivals_2026-10-15.json",
                     "673_true3d_gpu_api_arrivals_2026-10-16.json",
                     "673_wgpu_api_arrivals_2026-10-16.json",
                     "560_embedding_demo_api_arrivals_2026-10-16.json",
                     "705_volume_measure_api_arrivals_2026-10-16.json",
                     "706_object_detection_3d_api_arrivals_2026-10-17.json",
                     "560_dinov2_drop_in_api_arrivals_2026-10-17.json",
                     "560_cell_dino_checkpoints_api_arrivals_2026-10-18.json",
                     "703_background_update_and_uninstall_api_arrivals_2026-10-17.json",
                     "708_label_time_api_arrivals_2026-10-16.json",
                     "370_scorecard_states_and_export_api_arrivals_2026-10-15.json",
                     "install_cleanup_note_api_arrival_2026-10-14.json",
                     "thread_retire_api_arrivals_2026-10-13.json",
                     "dna_rain_change_event_api_arrival_2026-10-12.json",
                     "parascape_launcher_api_arrivals_2026-10-12.json",
                     "699_ssh_connection_worker_api_arrival_2026-10-14.json",
                     "reviewed_api_surface_arrivals_2026-10-15.json",
                     "561_classifier_api_arrivals_2026-10-15.json",
                     "180_session_figure_api_arrivals_2026-10-15.json",
                     "712_timelapse_test_data_api_arrivals_2026-10-18.json",
                     "thumbnail_popup_close_api_arrival_2026-10-21.json",
                     "538_718_calibrated_preview_and_metal_api_arrivals_2026-10-23.json",
                     "707_home_masthead_fit_api_arrival_2026-10-24.json",
                     "718_metal_reducer_method_api_arrivals_2026-10-24.json",
                     "718_metal_loader_iterator_api_arrival_2026-10-24.json",
                     "538_signed_cell_measurement_api_arrival_2026-10-24.json",
                     "707_api_help_label_size_hint_api_arrival_2026-10-24.json",
                     "707_background_imports_and_overview_defaults_api_arrivals_2026-10-25.json",
                     "733_easy_mode_api_arrivals_2026_10_26.json",
                     "733_navigator_ai_provider_api_arrival_2026-10-28.json",
                     "441_indexed_scanr_import_api_arrivals_2026-10-28.json"):
        entries = json.loads((pathlib.Path(__file__).resolve().parent
            / "data/release_contracts" / contract).read_text(encoding="utf-8"))
        if contract == "703_background_update_and_uninstall_api_arrivals_2026-10-17.json":
            entries = _posix_update_prepared_key_move(entries)
        contract_arrivals |= set(entries)
    # 2026-10-12: spacr-tutorial opens the online lessons; its contract
    # registers the three spacr.qt.tutorials arrivals and the removed
    # renderer, which was never in this inventory (*/qt/tutorial/* is ignored).
    contract_arrivals |= set(json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "tutorial_cli_api_changes_2026-10-12.json").read_text(encoding="utf-8"))["added"])
    late_sources = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "reviewed_api_surface_arrivals_2026-10-15.json").read_text(encoding="utf-8"))
    workspace_sources = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "180_session_figure_api_arrivals_2026-10-15.json").read_text(encoding="utf-8"))
    assert set(workspace_sources) == {
        "spacr.qt.widgets.figure_queue.FigureQueue.apply_workspace_state",
        "spacr.qt.widgets.figure_queue.FigureQueue.workspace_state",
    }
    assert not workspace_sources.keys() & late_sources.keys()
    late_sources = {**late_sources, **workspace_sources}
    late_parameters = {
        "spacr.install_cleanup.apply_optional_cleanup": (
            {"choices", "guard", "preview", "system"}, {"choices", "preview"},
            "function"),
        "spacr.install_cleanup.preview_optional_cleanup": (
            {"guard", "operation_id", "system"}, {"operation_id"}, "function"),
        **{f"spacr.qt.widgets.ai_toggle_label.AiToggleLabel.{name}": (
            {"event"}, {"event"}, "method") for name in (
                "focusInEvent", "focusOutEvent", "keyPressEvent")},
        "spacr.qt.widgets.measurement_compare_dialog.MeasurementComparePanel.apply_workspace_state": (
            {"state"}, {"state"}, "method"),
        "spacr.qt.widgets.measurement_compare_dialog.MeasurementComparePanel.workspace_state": (
            set(), set(), "method"),
        "spacr.qt.widgets.figure_queue.FigureQueue.apply_workspace_state": (
            {"state"}, {"state"}, "method"),
        "spacr.qt.widgets.figure_queue.FigureQueue.workspace_state": (
            set(), set(), "method"),
    }
    assert late_parameters.keys() == late_sources.keys() & by_symbol.keys()
    for symbol, (parameters, required, category) in late_parameters.items():
        item = by_symbol[symbol]
        assert item.parameters == item.accepted_documented_parameters == parameters
        assert item.required_parameters == required
        assert item.category == category and item.exposure == "autoapi"
        assert item.variant_count == 1
        assert item.docless_variant_count == item.constructor_prose_variant_count == 0
        assert not item.accepts_arbitrary_keywords
        assert item.docstring == late_sources[symbol]
    measure_sources = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "705_volume_measure_api_arrivals_2026-10-16.json").read_text(encoding="utf-8"))
    measure_parameters = {
        "spacr.measure.measure_volume_rows": (
            {"rows", "object_type", "progress"}, {"rows"}, "function"),
        "spacr.qt.widgets.organize_for_measure.MeasureVolumeDialog": (
            {"source_path", "parent", "spacing", "axes", "unit"},
            {"source_path"}, "constructor"),
        **{"spacr.qt.widgets.organize_for_measure.MeasureVolumeDialog." + name:
           (set(), set(), "method") for name in (
               "accept", "add_channel", "add_row", "remove_row", "requests")},
    }
    assert len(measure_sources) == 10 and len(measure_parameters) == 7
    assert measure_parameters.keys() == measure_sources.keys() & by_symbol.keys()
    assert measure_sources.keys() - measure_parameters.keys() == {
        "spacr.measure._write_volume_measurements.write",
        "spacr.measure.measure_volume_rows.report",
        "spacr.qt.screens.make_masks.MakeMasksScreen._start_volume_measurement.measure",
    }
    for symbol, (parameters, required, category) in measure_parameters.items():
        item = by_symbol[symbol]
        assert item.parameters == item.accepted_documented_parameters == parameters
        assert item.required_parameters == required
        assert item.category == category and item.exposure == "autoapi"
        assert item.variant_count == 1
        assert item.docless_variant_count == 0
        # The dialog's __init__ carries its own one-line prose (2026-10-17).
        assert item.constructor_prose_variant_count == (
            1 if category == "constructor" else 0)
        assert not item.accepts_arbitrary_keywords
        assert item.docstring == measure_sources[symbol]
    lineage_sources = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "708_label_time_api_arrivals_2026-10-16.json").read_text(encoding="utf-8"))
    lineage_parameters = {
        'spacr.qt.mask_engine.assign_lineage_label': (
            {'cell_uuid', 'frame', 'label', 'old_label', 'state'},
            {'frame', 'label', 'state'}),
        'spacr.qt.mask_engine.assign_object_label': (
            {'label', 'mask', 'x', 'y'},
            {'label', 'mask', 'x', 'y'}),
        'spacr.qt.mask_engine.assign_tracked_object': (
            {'cell_uuid', 'frame', 'mask', 'preferred_label', 'state', 'x', 'y'},
            {'cell_uuid', 'frame', 'mask', 'state', 'x', 'y'}),
        'spacr.qt.mask_engine.divide_lineage_cell': (
            {'daughter_names', 'frame', 'labels', 'parent_uuid', 'state'},
            {'daughter_names', 'frame', 'labels', 'parent_uuid', 'state'}),
        'spacr.qt.mask_engine.load_mask_lineage': (
            {'filename', 'folder', 'masks_dir'},
            {'filename', 'folder'}),
        'spacr.qt.mask_engine.load_mask_metadata': (
            {'filename', 'folder', 'masks_dir'},
            {'filename', 'folder'}),
        'spacr.qt.mask_engine.merge_lineage_states': (
            {'active', 'frame', 'incoming'},
            {'active', 'incoming'}),
        'spacr.qt.mask_engine.new_lineage_cell': (
            {'frame', 'label', 'name', 'state'},
            {'frame', 'label', 'name', 'state'}),
        'spacr.qt.mask_engine.prune_lineage_frame': (
            {'frame', 'mask', 'state'},
            {'frame', 'mask', 'state'}),
        'spacr.qt.mask_engine.rename_lineage_cell': (
            {'cell_uuid', 'name', 'state'},
            {'cell_uuid', 'name', 'state'}),
        'spacr.qt.mask_engine.restore_lineage_state': (
            {'current', 'restored'},
            {'current', 'restored'}),
        'spacr.qt.mask_engine.validate_lineage': (
            {'state'},
            set()),
    }
    assert len(lineage_sources) == 13 and len(lineage_parameters) == 12
    assert lineage_parameters.keys() == lineage_sources.keys() & by_symbol.keys()
    assert lineage_sources.keys() - lineage_parameters.keys() == {
        "spacr.qt.screens.make_masks.MakeMasksScreen._prepare_label_assignment.commit",
    }
    for symbol, (parameters, required) in lineage_parameters.items():
        item = by_symbol[symbol]
        assert item.parameters == item.accepted_documented_parameters == parameters
        assert item.required_parameters == required
        assert item.category == "function" and item.exposure == "autoapi"
        assert item.variant_count == 1
        assert item.docless_variant_count == item.constructor_prose_variant_count == 0
        assert not item.accepts_arbitrary_keywords
        assert item.docstring == lineage_sources[symbol]
    help_changes = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts" / "411_help_api_changes_2026-10-18.json").read_text(encoding="utf-8"))
    help_arrivals = help_changes["added"]
    press_symbol = "spacr.qt.screens.regression.HitsOpener.press"
    assert set(help_arrivals) == {
        "spacr.qt.preferences._count_store_moves.set_path",
        "spacr.qt.screens.settings_model._import_attribution_off_the_gui_thread._work",
        press_symbol,
    }
    assert help_arrivals.keys() & by_symbol.keys() == {press_symbol}
    press = by_symbol[press_symbol]
    assert press.parameters == press.accepted_documented_parameters == {"_checked"}
    assert not press.required_parameters and not press.accepts_arbitrary_keywords
    assert press.category == "method" and press.exposure == "autoapi"
    assert press.variant_count == 1
    assert press.docless_variant_count == press.constructor_prose_variant_count == 0
    assert press.docstring == help_arrivals[press_symbol]
    regression_tree = ast.parse((pathlib.Path(__file__).resolve().parents[1]
        / "spacr/qt/screens/regression.py").read_text(encoding="utf-8"))
    hits_class = next(node for node in regression_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "HitsOpener")
    press_node = next(node for node in hits_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "press")
    assert [arg.arg for arg in press_node.args.args] == ["self", "_checked"]
    assert not press_node.args.posonlyargs and not press_node.args.kwonlyargs
    assert len(press_node.args.defaults) == 1
    assert ast.literal_eval(press_node.args.defaults[0]) is False
    assert not help_arrivals.keys() & contract_arrivals
    contract_arrivals |= help_arrivals.keys()
    approval_preferences = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "43_approval_and_cached_preferences_api_arrivals_2026-10-18.json").read_text(encoding="utf-8"))
    assert approval_preferences.pop("spacr.qt.preferences._count_store_writes.write")
    assert "spacr.qt.preferences._count_store_writes.write" not in by_symbol
    approval_parameters = {
        "spacr.qt.ai.prompts.tool_approval_note": ({"provider_name"}, "function"),
        "spacr.qt.ai.providers.ClaudeCliProvider.allow_once": (
            {"denials", "session_id"}, "method"),
        "spacr.qt.ai.providers.describe_tool_call": ({"denial"}, "function"),
        "spacr.qt.ai.providers.tool_rule": ({"denial"}, "function"),
    }
    assert approval_preferences.keys() - approval_parameters.keys() == {
        "spacr.qt.preferences._remembered.read",
    }
    assert approval_preferences.keys() & by_symbol.keys() == approval_parameters.keys()
    assert not approval_preferences.keys() & contract_arrivals
    for symbol, (parameters, category) in approval_parameters.items():
        item = by_symbol[symbol]
        assert item.parameters == item.accepted_documented_parameters == parameters
        assert item.required_parameters == parameters
        assert item.category == category and item.exposure == "autoapi"
        assert item.variant_count == 1
        assert item.docless_variant_count == item.constructor_prose_variant_count == 0
        assert not item.accepts_arbitrary_keywords
        assert item.docstring == approval_preferences[symbol]
    contract_arrivals |= approval_parameters.keys()
    assert contract_arrivals & by_symbol.keys()
    callables = [item for item in callables if item.symbol not in contract_arrivals]
    by_symbol = {item.symbol: item for item in callables}
    private_field_sources = {
        'spacr.crop_loader.CropPlan': {
            '_source': '_source: Any = field(default=None, repr=False, compare=False)',
        },
        'spacr.model_zoo.ModelEntry': {
            '_curated_card': '_curated_card: bool = _dc_field(default=False, compare=False, repr=False)',
        },
        'spacr.ome_zarr.OmeZarrImage': {
            '_store': '_store: Any = field(default=None, repr=False, compare=False)',
        },
        'spacr.ops_stitch.StitchedWell': {
            '_residuals': '_residuals: Optional[np.ndarray] = field(default=None, repr=False)',
        },
        'spacr.run_journal.Run': {
            '_path_candidates': '_path_candidates: List[Tuple[str, Path, bool]] = field(default_factory=list, repr=False)',
            '_baseline': '_baseline: Dict[str, Tuple[int, int]] = field(default_factory=dict, repr=False)',
            '_start_cpu_s': '_start_cpu_s: float = field(default_factory=time.process_time, repr=False)',
            '_ledgers': '_ledgers: List[Dict[str, Any]] = field(default_factory=list, repr=False)',
        },
        'spacr.runctx.RunContext': {
            '_resource_sampler': '_resource_sampler: Any = field(default=None, repr=False)',
        },
    }
    from dataclasses import field
    import time

    private_parameters = {}
    for symbol, expected_declarations in private_field_sources.items():
        item = by_symbol[symbol]
        module, _, class_name = symbol.rpartition(".")
        source_path = pathlib.Path(__file__).resolve().parents[1] / (
            module.replace(".", "/") + ".py")
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        declaration = next(node for node in tree.body
                           if isinstance(node, ast.ClassDef)
                           and node.name == class_name)
        source_fields = {node.target.id: node for node in declaration.body
                         if isinstance(node, ast.AnnAssign)
                         and isinstance(node.target, ast.Name)
                         and node.target.id in expected_declarations}
        assert {key: ast.unparse(node) for key, node in source_fields.items()} == expected_declarations
        names = set(expected_declarations)
        assert item.category == "dataclass_constructor"
        assert item.exposure == "autoapi"
        assert names <= item.parameters & item.accepted_documented_parameters
        assert not names & item.required_parameters
        assert item.variant_count == 1 and not item.accepts_arbitrary_keywords
        projected = ast.ClassDef(
            name=class_name, bases=[], keywords=[],
            body=list(source_fields.values()),
            decorator_list=declaration.decorator_list,
        )
        projection = ast.Module(body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            projected,
        ], type_ignores=[])
        namespace = {"__name__": __name__, "dataclass": dataclass,
                     "field": field, "_dc_field": field, "time": time}
        exec(compile(ast.fix_missing_locations(projection),
                     "<source-private-dataclass-fields>", "exec", dont_inherit=True), namespace)
        constructor = namespace[class_name]
        signature = inspect.signature(constructor)
        assert set(signature.parameters) == names
        assert all(parameter.default is not inspect.Parameter.empty
                   for parameter in signature.parameters.values())
        values = {name: object() for name in names}
        instance = constructor(**values)
        assert all(getattr(instance, name) is value for name, value in values.items())
        private_parameters[symbol] = names
    artifact_symbol = "spacr.torch_artifacts.load_model_artifact"
    artifact = by_symbol[artifact_symbol]
    artifact_parameters = {"path", "map_location", "model", "strict", "weights_only"}
    assert artifact.parameters == artifact.accepted_documented_parameters == artifact_parameters
    assert artifact.required_parameters == {"path"}
    assert artifact.category == "function" and artifact.exposure == "autoapi"
    assert _documented_parameter_names(artifact.docstring) == artifact_parameters
    artifact_tree = ast.parse((pathlib.Path(__file__).resolve().parents[1]
                              / "spacr/torch_artifacts.py").read_text(encoding="utf-8"))
    artifact_node = next(node for node in artifact_tree.body
                         if isinstance(node, ast.FunctionDef)
                         and node.name == "load_model_artifact")
    weights_argument = next(arg for arg in artifact_node.args.kwonlyargs
                            if arg.arg == "weights_only")
    assert ast.unparse(weights_argument.annotation) == "bool"
    assert ast.literal_eval(_declared_defaults(artifact_node)["weights_only"]) is False
    assert "weights_only" not in artifact.required_parameters
    private_parameters[artifact_symbol] = {"weights_only"}
    callables = [replace(item,
                         parameters=item.parameters - private_parameters[item.symbol],
                         accepted_documented_parameters=(
                             item.accepted_documented_parameters - private_parameters[item.symbol]))
                 if item.symbol in private_parameters else item for item in callables]
    by_symbol = {item.symbol: item for item in callables}
    # 2026-10-15 item 700: -23 callables with the cli_setup_panel and
    # provider_marks modules and SetupSlides.provider_status.
    # 2026-10-19: -1, FoldButton.paintEvent retired (native verdict-dot layer).
    # 2026-10-19 item 600: -14 callables with ChannelSortDialog and
    # RegexWindow deleted from spacr.qt.widgets.channel_sort_dialog.
    # 2026-10-31: +8 callables, all documented: MakeMasksScreen.showEvent,
    # SettingsSearchBar.event, theme.stack_when_narrow,
    # PairedFileTableWidget.eventFilter, flow.keep_wrapped_height,
    # flow.labelled, model_zoo_picker.drawing_in_steps and Toggle.changeEvent.
    # 2026-11-01 items 748/749: +2 callables, both documented:
    # GateEditorPanel.run_cluster_in_background and
    # GateEditorScreen.save_graph_in_background (LabelsLayer.color and
    # .contour are properties).
    # 2026-11-01 item 749: +1 callable, documented:
    # OrganismScreen.refresh_maturity_visibility.
    # 2026-11-03 item 749: +3 callables, all documented: dock.SectionHeader's
    # set_open, event and paintEvent (the Dock heading fold glyph).
    # 2026-11-05 items 791, 770, 771: +17 module-level functions, all
    # documented: sp_stats.flag_degenerate_features, batch_correction's
    # spherize_features and harmony_embedding, and the fourteen public
    # functions of the new spacr.division_analysis module.
    # 2026-11-06 item 773: +1 callable, documented:
    # illumination.IlluminationField.correct_window.
    # 2026-11-06 item 816 (recruitment report): +42 callables, all
    # documented: the public functions, dataclasses and Layout.width_mm of
    # the new spacr.assay_report module and the outlier, bracket, axis and
    # style helpers added to spacr.assay_panels.
    # 2026-11-09 item 873: +21 callables, all documented: the decode
    # primitives added to spacr.ops_sbs (decoy_library, LibraryMatcher and
    # its match, library_calibrated_bases, runner_up_consistent,
    # nearest_boundaries, vote_mapped_reads, vote_pixels) and the public
    # functions of the new spacr.ops_decode module.
    # 2026-11-09 items 876 and 877: +7 functions, all documented, of
    # spacr.ops_decode: genotype_confidence, false_call_tables,
    # false_call_model, write_well_calls, confidence_outputs,
    # false_call_outputs and run_decode_qc.
    # 2026-11-09 item 878: +6 functions, all documented, of spacr.ops_decode:
    # match_units, call_category, compare_field, compare_summary,
    # compare_region and run_compare_calls.
    # 2026-11-10, integration of the BMC paper items 871-911: -34, the
    # 873/876/877/878 callables above now leave this count with the rest
    # of the paper items' public callables, which
    # _validated_bmc_paper_items_callables checks against the arrival
    # contract 871_911_bmc_paper_items_api_arrivals_2026-11-09.json.
    # 2026-11-21, item 1002: +1, spacr.settings.unknown_setting_keys (arrival
    # contract 1002_settings_unknown_keys_api_arrivals_2026-11-20.json).
    # 2026-11-24, unified-store step S6: -20, ReadOnlyDb (16), WritableDb (3)
    # and build_update left spacr.qt.screens.db_browser for
    # spacr.store_browse.StoreDb (retirement contract
    # s6_db_browser_sqlite_api_retirement_2026-11-24.json).
    assert len(callables) == len(by_symbol) == 9999
    # +30 function, +14 method, +1 constructor, +4 dataclass_constructor
    # on 2026-09-10 -- the OPS modules are mostly module-level functions,
    # which is why `function` carries most of the move, and the four
    # dataclasses are Registration, StitchedWell, Alignment and WellLayout.
    # -6 function, -3 method, -1 constructor on the withdrawal of the
    # same four symbols: the two module-level helpers and three of
    # `layout_policy`'s functions are the six, `TourPilot.dragged`,
    # `.restarted` and `.steer` are the three methods, and `TourPilot`
    # itself is the constructor. `.flying` is a property and lands in
    # neither bucket, which is why the numbers do not sum to twelve.
    # +24 function, +6 method, +5 dataclass_constructor, +2
    # exception_constructor on 2026-09-11 -- the same 37 the total above
    # decomposes. The new modules are mostly module-level functions, which
    # is why `function` carries two thirds of the move; the five dataclasses
    # are EmbeddingResult, EmbeddingSpec, Window, InteractionSurface and
    # SelectivityIndex, and the two exceptions are EmbeddingError and
    # ComposeError.
    # +25 function, +11 method, +7 dataclass_constructor, +3
    # exception_constructor, +1 constructor on 2026-09-11 -- the same 47.
    # The OPS and dose-response modules are mostly module-level functions,
    # which is why `function` carries over half the move; the seven
    # dataclasses are WindowObject, PlateObject, Readiness, PlateSpec,
    # PlateReport, PooledFit and Checkerboard, and the three exceptions are
    # ObjectsError, SampleError and StoreError.
    # `function` 3,723 -> 3,724 on 2026-09-12, the same single arrival as
    # the total above: `border_rules_agree` is a module-level function, so
    # it lands in this bucket and in no other. A count that moved here
    # WITHOUT the total moving, or the other way round, would mean a
    # symbol changed category rather than arrived.
    # All five moving categories are Map Barcodes (c753b7de7), +63 in total
    # and the per-category split is the evidence that they ARRIVED rather
    # than changed category: function +18, method +33, constructor +2,
    # dataclass_constructor +8, namedtuple_constructor +2. Nothing was
    # removed, and the two unmoved buckets (exception_constructor,
    # inherited_or_default_constructor) are the ones a recategorisation
    # would have disturbed.
    # 2026-09-15 (372 PART 14-M): function 3,778 -> 3,783 and
    # dataclass_constructor 472 -> 473, the same +6 as the total; no other
    # bucket moved, so nothing changed category.
    # 2026-11-24, unified-store step S6: function -1 (build_update), method
    # -17 and constructor -2 (ReadOnlyDb and WritableDb), the 20 retired
    # Browser handles; no other bucket moved.
    assert Counter(item.category for item in callables) == {
        # 2026-09-14, +45 total measured per category against 49c1189f7:
        # function +32, method +5, dataclass_constructor +5,
        # exception_constructor +3, and the three constructor buckets
        # unmoved. The per-category split is the point -- a +45 arriving as
        # +45 functions would be a different event from this one, and the
        # total alone cannot tell them apart.
        # 3,777 -> 3,778 on 2026-09-15, +1: `mark_to_start_on` is a
        # module-level function, so it lands here and in no other category --
        # the same single arrival as the total above. Subtracted, 3,777.
        # 3,778 -> 3,783 on 2026-09-15 (372), +5: five of its six arrivals
        # are module-level functions; AlignedField is the sixth, below.
        # -7 on 2026-09-15 with the old OPS engine: ops_preprocess,
        # stitch_cycle_wells, get_preprocess_ops_settings,
        # align_image_to_stitch and the three spacr.settings defaults.
        # +11 on 2026-09-15: 412's seven and 416's four module-level
        # functions. Subtracted, 3,776.
        # 2026-09-20: see the note above this assertion. The seven
        # buckets sum to 9,047, which is the total pinned there.
        # 2026-09-25: +47 function (+48 / -1), +56 method, +4 constructor,
        # +1 dataclass_constructor (mask_comparison.Layer); see the 2026-09-25 note at the callable total.
        # Then +6 function, +3 method, +1 constructor with the rebase's ten,
        # and +17 function, +23 method, +1 constructor, +2 inherited, +4
        # namedtuple with the 47 from 03a02c3b8.
        # Item 528: +5 function, +5 method, +1 constructor.
        # Item 474: +2 function, +1 method.
        # 2026-09-26: +24 function (+26 / -2), +29 method, +3 constructor
        # (ColumnTextScale, DockEdge, DiameterDialog); see the callable total.
        # Item 545: +14 function (mask_io), +4 method (MakeMasksScreen).
        # 4,379 -> 4,380 with item 588's mask_engine.fill_label_holes.
        # Item 570: +15 function, +7 method, +2 dataclass_constructor
        # (MedianPolish, ArrayedHitResult), +1 exception_constructor
        # (HitScoringError); see the callable total.
        # Items 544 and 573: +4 function (spacr.run_journal).
        # Item 593: +33 function, +14 method, +3 constructor (the three
        # dialogs of qt.widgets.channel_sort_dialog), +8 dataclass_constructor
        # (channel_sorting and folder_consolidation result records).
        # Item 592: -2 function (preferences.get/set_object_grid_enabled).
        # Item 600, 2026-09-29: +1 function (drop_classification.classify_drop).
        # Items 672/673, 2026-10-10: +2 function (mask_engine's
        # load_volume_image_and_mask and save_volume_mask).
        # Item 690, 2026-10-11: +9 function (spacr.io's five TEM readers,
        # mask_engine.pixel_size_nm, make_masks_demo's three TEM loaders).
        # Item 700, 2026-10-15: -5 function (provider_marks' claude_path,
        # gemini_path, github_path, gpt_path and mark_for).
        # 2026-10-31: +4 function (theme.stack_when_narrow, flow.labelled,
        # flow.keep_wrapped_height, model_zoo_picker.drawing_in_steps).
        # 2026-11-05 items 791, 770, 771: +17 function, the module-level
        # functions named in the total.
        # 2026-11-09 item 873: +19 function, +1 method, +1 constructor
        # (spacr.ops_sbs.LibraryMatcher with its match).
        # 2026-11-09 items 876 and 877: +7 function.
        # 2026-11-09 item 878: +6 function.
        # 2026-11-10: the 873/876/877/878 callables leave these counts with
        # the rest of the BMC paper items' public callables, which the
        # arrival contract 871_911_bmc_paper_items_api_arrivals_2026-11-09.json
        # checks (-32 function, -1 method, -1 constructor).
        "function": 4523,
        # -9 on 2026-09-15: the seven spacrStitcher methods,
        # StitchedMultiAligner.align and FOVAlignAndCropper.run.
        # Items 591-592: +2 method (the object grid's filter rows and the
        # alpha section heading).
        # Item 600: +8 method (OrganizeForMeasureDialog's public methods).
        # Item 684: +2 method (MainWindow.snap_window,
        # AmbientWidget.set_click_ripples).
        # Items 672/673: +18 method (EditableVolumeGate, VolumeMaskSession,
        # GateCanvas.volume_surface_at, MakeMasksScreen.open_volume).
        # Item 700, 2026-10-15: -16 method (CliSetupPanel's nine,
        # ProviderMark's six and SetupSlides.provider_status).
        # 2026-10-19: -1 method, FoldButton.paintEvent retired.
        # Item 600, 2026-10-19: -12 method (ChannelSortDialog's nine,
        # RegexWindow's three).
        # 2026-10-31: +4 method (MakeMasksScreen.showEvent,
        # SettingsSearchBar.event, PairedFileTableWidget.eventFilter,
        # Toggle.changeEvent).
        # 2026-11-01 items 748/749: +2 method
        # (GateEditorPanel.run_cluster_in_background,
        # GateEditorScreen.save_graph_in_background).
        # 2026-11-01 item 749: +1 method
        # (OrganismScreen.refresh_maturity_visibility).
        # 2026-11-03 item 749: +3 method (dock.SectionHeader.set_open, .event and .paintEvent).
        # 2026-11-06 item 773: +1 method (IlluminationField.correct_window).
        "method": 4260,
        # -3 on 2026-09-15: spacrStitcher, StitchedMultiAligner and
        # FOVAlignAndCropper.
        # Item 600: +1 constructor (OrganizeForMeasureDialog).
        # Item 673: +1 constructor (VolumeMaskSession).
        # Item 690: +1 constructor (spacr.io.MissingTEMReader).
        # Item 700: -2 constructor (CliSetupPanel, ProviderMark).
        # Item 600, 2026-10-19: -2 constructor (ChannelSortDialog, RegexWindow).
        "constructor": 458,
        # 473 -> 474 on 2026-09-15, +1: `SearchThresholds` is a frozen
        # dataclass, so it lands here and in no other category.
        # +2 on 2026-09-15: spacr.install_cleanup.InstallRecord and
        # RemovalReport. Subtracted, 474.
        # Item 600: +1 (DropClassification).
        # Item 672: +2 (EditableVolumeGate, VolumeAnchor).
        "dataclass_constructor": 523,
        "namedtuple_constructor": 24,
        "exception_constructor": 150,
        "inherited_or_default_constructor": 61,
    }
    # 8,493 -> 8,530, the same +37: every new callable is rendered by
    # autoapi, so this tracks the total rather than diverging from it. The
    # two cli-only and three compatibility entries are unchanged, which is
    # the part worth asserting -- a new symbol that reached only the CLI
    # would be a different event.
    # 8,530 -> 8,577, the same +47: every new callable is rendered by
    # autoapi, so this tracks the total. `cli_only` and `compatibility` are
    # unchanged, which is the part worth asserting -- a new symbol reaching
    # only the CLI would be a different event.
    # `autoapi` 8,579 -> 8,580, the same arrival again: a public function
    # in a rendered module is exposed by autoapi and by nothing else, so
    # `cli_only` and `compatibility` are unmoved. Those two are the buckets
    # that would catch a symbol reaching the user by some other route.
    # `autoapi` 8,583 -> 8,646, the same +63: every Map Barcodes callable is
    # rendered by autoapi and by nothing else, so `cli_only` and
    # `compatibility` are unmoved. Those two are the buckets that would catch
    # a symbol reaching the user by some other route.
    # `autoapi` 8,692 -> 8,698 on 2026-09-15, the same +6: 372's callables
    # reach the user by no other route.
    assert Counter(item.exposure for item in callables) == {
        # 8,646 -> 8,691, the same +45: every new callable is rendered by
        # autoapi and by nothing else, so `cli_only` and `compatibility` are
        # unmoved. Those two are the buckets that would catch a symbol
        # reaching the user by some other route.
        # 8,691 -> 8,692 on 2026-09-15, the same +1: `mark_to_start_on` is
        # rendered by autoapi and by nothing else. Subtracted, 8,691.
        # 8,692 -> 8,698 on 2026-09-15, the same +6: 372's six callables
        # reach the user through autoapi and no other route.
        # 8,698 -> 8,679 on 2026-09-15, the same -19: every deleted callable
        # was rendered by autoapi and by nothing else.
        # 8,679 -> 8,680 on 2026-09-15, +1: `SearchThresholds` is rendered
        # by autoapi and by nothing else.
        # 8,680 -> 8,693 on 2026-09-15, the same +13: 412's and 416's
        # callables are rendered by autoapi and by nothing else.
        # 8,693 -> 9,042 on 2026-09-20, the same +349: every callable
        # that arrived in the five days is rendered by autoapi and by
        # nothing else, so cli_only and compatibility are unmoved --
        # which is what those two buckets are for.
        # 9,522 -> 9,630 -> 9,640 -> 9,687 on 2026-09-25, as the total.
        # 9,716 -> 9,727 with item 528's eleven, as the total.
        # 9,730 -> 9,784 on 2026-09-26, +56 / -2, as the total.
        # 9,784 -> 9,802 with item 545's eighteen, as the total.
        # 9,802 -> 9,803 with item 588's mask_engine.fill_label_holes.
        # 9,803 -> 9,828 with item 570's 25, as the total.
        # 9,828 -> 9,832 with items 544 and 573's four, as the total.
        # 9,832 -> 9,890 with item 593's 58, as the total.
        # Item 600, 2026-09-29: +11.
        # Items 672/673, 2026-10-10: +23, as the total.
        # Item 690, 2026-10-11: +10, as the total.
        # Item 700, 2026-10-15: -23, as the total.
        # 2026-10-19: -1, FoldButton.paintEvent retired.
        # Item 600, 2026-10-19: -14, as the total.
        # 2026-10-31: +8 autoapi, the eight callables named in the total.
        # 2026-11-01 items 748/749: +2 autoapi, the two Gate Editor
        # background routes named in the total.
        # 2026-11-01 item 749: +1 autoapi, OrganismScreen.refresh_maturity_visibility.
        # 2026-11-03 item 749: +3 autoapi, dock.SectionHeader.set_open, .event and .paintEvent.
        # 2026-11-05 items 791, 770, 771: +17 autoapi, the functions named in the total.
        # 2026-11-06 item 773: +1 autoapi, IlluminationField.correct_window.
        "autoapi": 9994,
        "cli_only": 2,
        "compatibility": 3,
    }
    # 8,469 -> 8,470 and 8,455 -> 8,456 in the single-variant bucket: the
    # one new callable has one signature, like almost every other. The
    # seven two-variant entries are unchanged, which is the part worth
    # asserting -- a new overload pair would be a different event.
    # 8,472 -> 8,466 with the six retired space accessors.
    # 8,466 -> 8,515, the same +49: none of the new callables carries a
    # second prose variant, so variants track callables one for one.
    # 8,515 -> 8,505, the same -10 as every other callable figure: none
    # of the withdrawn ones carried a second prose variant either, so
    # variants keep tracking callables one for one.
    # 8,505 -> 8,542, the same +37: none of the new callables carries a
    # second prose variant either, so variants keep tracking callables one
    # for one and the seven two-variant entries are unchanged. That last
    # part is the one worth asserting -- a new overload pair would be a
    # different event from a new callable.
    # 8,542 -> 8,589, the same +47: none of the new callables carries a
    # second prose variant, so variants keep tracking callables one for one
    # and the seven two-variant entries are unchanged.
    # 8,589 -> 8,592 and the single-variant bucket 8,575 -> 8,578, the same
    # arrivals as the total: none of them carries a second prose variant, so
    # variants keep tracking callables one for one and the seven two-variant
    # entries are unchanged. That last part is the one worth asserting -- a
    # new overload pair would be a different event from a new callable.
    # 8,595 -> 8,658, the same +63: none of the Map Barcodes callables
    # carries a second prose variant, so variants keep tracking callables one
    # for one and the seven two-variant entries are unchanged. That last part
    # is the one worth asserting -- a new overload pair would be a different
    # event from a new callable.
    # 8,658 -> 8,703, the same +45: each new callable has exactly one
    # variant, so this tracks the inventory rather than diverging from it.
    # Diverging is the interesting case and the reason it is counted apart.
    # 8,703 -> 8,704 on 2026-09-15, the same +1: one signature, one variant.
    # Subtracted, 8,703.
    # 8,704 -> 8,710 on 2026-09-15, the same +6: each of 372's six
    # callables has exactly one prose variant.
    # 8,710 -> 8,691 on 2026-09-15, the same -19: each deleted callable had
    # exactly one prose variant.
    # 8,691 -> 8,692 on 2026-09-15, +1: `SearchThresholds` has one
    # signature, so variants keep tracking callables one for one.
    # 8,692 -> 8,705 on 2026-09-15, the same +13: each of 412's and 416's
    # callables has exactly one prose variant.
    # 8,705 -> 9,054 on 2026-09-20, moving with the inventory above.
    # 9,534 -> 9,642 -> 9,652 -> 9,699 on 2026-09-25: +108, +10, +47.
    # 9,728 -> 9,739 with item 528's eleven, one prose variant each.
    # 9,742 -> 9,796 on 2026-09-26, +56 / -2 with the total, one each.
    # 9,796 -> 9,814 with item 545's eighteen, one prose variant each.
    # 9,814 -> 9,815 with item 588's mask_engine.fill_label_holes.
    # 9,815 -> 9,840 with item 570's 25, one prose variant each.
    # 9,840 -> 9,844 with items 544 and 573's four, one prose variant each.
    # 9,844 -> 9,902 with item 593's 58, one prose variant each.
    # Item 600, 2026-09-29: +11 callables (drop_classification, organize_for_measure).
    # Item 684: +2, snap_window and set_click_ripples, one variant each.
    # Items 672/673, 2026-10-10: +23 callables, one prose variant each.
    # Item 690, 2026-10-11: +10 variants, one per new callable.
    # Item 700, 2026-10-15: -23, one per retired callable.
    # 2026-10-19: -1, FoldButton.paintEvent retired.
    # Item 600, 2026-10-19: -14, one per retired callable.
    # 2026-11-01 items 748/749: +2, one per Gate Editor background route.
    # 2026-11-01 item 749: +1, OrganismScreen.refresh_maturity_visibility.
    # 2026-11-03 item 749: +3, dock.SectionHeader.set_open, .event and .paintEvent.
    # 2026-11-05 items 791, 770, 771: +17, one variant each: sp_stats.flag_degenerate_features, batch_correction.spherize_features and .harmony_embedding, and the fourteen spacr.division_analysis functions.
    # 2026-11-06 item 773: +1, IlluminationField.correct_window.
    # 2026-11-21 item 1002: +1, spacr.settings.unknown_setting_keys.
    # 2026-12-25 train 1632: the 44 callables retired since 2026-11-25 leave the totals: function -1, method -41,
    # constructor -1, inherited_or_default_constructor -1 (api_docs_arrivals_2026-12-25.json); the arrivals are projected out.
    assert sum(item.variant_count for item in callables) == 10006
    # The single-variant bucket 8,581 -> 8,644, the same +63, and the
    # two-variant bucket is unchanged at 7.
    # Single-variant bucket +6 on 2026-09-15; the two-variant bucket stays 7.
    assert Counter(item.variant_count for item in callables) == {
        # 8,689 -> 8,690 on 2026-09-15 with `mark_to_start_on`.
        # 8,690 -> 8,696 on 2026-09-15 with 372's six, one variant each.
        # 8,696 -> 8,677 on 2026-09-15: the 19 deleted callables, one variant each.
        # 8,678 -> 8,691 on 2026-09-15 with 412's and 416's 13, one variant each.
        # 8,691 -> 9,040 on 2026-09-20: every callable that arrived in
        # the five days has exactly one variant, and the seven
        # two-variant ones are unmoved.
        # 9,520 -> 9,628 -> 9,638 -> 9,685 on 2026-09-25, as the sum above.
        # 9,725 -> 9,782 on 2026-09-26, as the sum above.
        # 9,782 -> 9,800 with item 545, as the sum above.
        # 9,800 -> 9,801 with item 588's mask_engine.fill_label_holes.
        # 9,801 -> 9,826 with item 570, as the sum above.
        # 9,826 -> 9,830 with items 544 and 573, as the sum above.
        # 9,830 -> 9,888 with item 593, as the sum above.
        # Item 600: +11.
        # Item 684: +2, as the sum above.
        # Items 672/673, 2026-10-10: +23 single-variant callables.
        # Item 700, 2026-10-15: -23, the retired setup callables.
        # 2026-10-19: -1, FoldButton.paintEvent retired.
        # Item 600, 2026-10-19: -14, ChannelSortDialog and RegexWindow.
        # 2026-11-01 items 748/749: +2, the two Gate Editor background routes.
        # 2026-11-01 item 749: +1, OrganismScreen.refresh_maturity_visibility.
        # 2026-11-03 item 749: +3, dock.SectionHeader.set_open, .event and .paintEvent.
        # 2026-11-05 items 791, 770, 771: +17, the seventeen new module-level functions.
        # 2026-11-06 item 773: +1, IlluminationField.correct_window.
        1: 9992,
        2: 7,
    }
    # RE-RECORDED 2026-09-05: 92 -> 171 -> 177 -> 185 -> 199 -> 205 -> 212 -> 220 -> 238 -> 250 -> 264 -> 279 -> 297 -> 311 -> 320 -> 330. Every one of those is a
    # constructor that gained an ``__init__`` docstring, so the number is the
    # documentation count and it may only go up; a fall means prose was lost.
    # 393 -> 394 on 2026-09-10: one constructor gained an __init__
    # docstring. The direction check the comment above states still
    # holds -- it rose.
    #
    # 394 -> 393 LATER THE SAME DAY, AND THIS ONE IS A FALL. The rule
    # above says a fall means prose was lost, and that is the right alarm
    # -- but the event here is different and is why the number moves
    # rather than the rule. `TourPilot.__init__`'s prose was WITHDRAWN
    # with the class, which was never public API: it has one caller,
    # inside `fractal_travel` itself. The prose still exists in the
    # source and still explains the constructor to anyone reading it; it
    # simply is not on a surface nine locales have to translate.
    #
    # A LOST DOCSTRING AND A WITHDRAWN SYMBOL LOOK IDENTICAL TO THIS
    # ASSERTION, which is the reason to write down which one happened.
    # If this falls again with no note beside it, assume the first.
    # 393 -> 394 on 2026-09-11, and BOTH sums move together, which is the
    # shape that says a constructor was added rather than a docstring lost.
    # The one is `spacr.qt.screens.embeddings.EmbeddingsScreen`, 386's
    # screen: a QWidget subclass, so it is a `constructor` rather than a
    # `dataclass_constructor`, and its `__init__` carries prose. Every
    # other new callable this day is a function, a method or a dataclass.
    # 394 -> 396 on 2026-09-13, and BOTH sums move together, which is the
    # shape that says constructors were added rather than docstrings lost.
    # The two are `spacr.qt.screens.map_barcodes.BarcodeSearchPanel` and
    # `spacr.qt.widgets.read_view.ReadView` -- QWidget subclasses, so they
    # are `constructor` rather than `dataclass_constructor`, and both
    # `__init__` carry prose. Every other Map Barcodes callable is a
    # function, a method or a dataclass.
    # 396 -> 393 on 2026-09-15, and BOTH sums move together again: the old OPS
    # engine's deletion took 3 constructors whose `__init__` carried prose
    # (FOVAlignAndCropper, StitchedMultiAligner, spacrStitcher), each with one variant, and no docstring was lost elsewhere.
    # 393 -> 408 on 2026-09-20. The direction check the comment above
    # states still holds: it rose, so no constructor prose was lost.
    # 439 -> 443 on 2026-09-25: ProgressLine, MaskComparisonDialog,
    # PictureCanvas and SegmentationViews; 444 with SpotDetectorCombo; 445
    # with ObjectFilterList; 447 with ContributeDialog and ConsentDialog (523);
    # after merging nightly (503/507/525/526), 448; 449 with
    # ContributeMasksDialog (528); 452 on 2026-09-26 with ColumnTextScale,
    # DockEdge (529) and DiameterDialog (533); 455 on 2026-09-28 with item
    # 593's ExampleSetsDialog, RegexWindow and ChannelSortDialog.
    # 456 on 2026-09-29 with item 600's OrganizeForMeasureDialog.
    # 463 on 2026-10-10 with item 673's VolumeMaskSession.
    # 464 on 2026-10-11 with item 690's spacr.io.MissingTEMReader.
    # 462 on 2026-10-15: item 700 retires CliSetupPanel and ProviderMark.
    # 460 on 2026-10-19: item 600 retires ChannelSortDialog and RegexWindow.
    # 461 on 2026-11-06: item 816's assay_panels.outlier_policy documents
    # its __init__, the one new constructor.
    # 462 on 2026-11-09: item 873's ops_sbs.LibraryMatcher documents its
    # __init__.
    assert sum(
        item.constructor_prose_variant_count for item in callables
    ) == 458
    assert sum(
        item.constructor_prose_variant_count > 0 for item in callables
    ) == 458
    # RE-RECORDED 2026-09-07, and the direction check still holds: every
    # figure moved UP with the nine new callables and not one fell.
    # 16,654 -> 16,681 parameters and 8,436 -> 8,452 required. The
    # constructor-prose sums do NOT move, which is the expected shape --
    # the nine are functions and a dataclass, so none of them is a
    # constructor that gained an ``__init__`` docstring.
    # 16,681 -> 16,685 and 8,452 -> 8,453 on 2026-09-08. Four parameters
    # from three callables, and only one of them is required:
    #
    #   +2  active_learning.retrain_round gained `balance` and
    #       `synthetic_negatives`, both keyword-with-default.
    #   +1  qt.path_probe.prime gained `want_dir`, likewise.
    #   +1  RegexEditorDialog.resizeEvent is the new callable, and its
    #       `event` is the one REQUIRED parameter in the set -- which is
    #       why the required total moves by one where the parameter total
    #       moves by four.
    # 16,694 -> 16,690: four parameters left with the six retired space
    # accessors (two took none). Required falls 8,454 -> 8,452.
    # 16,690 -> 16,837 on 2026-09-10: the OPS surface again. Required
    # rises 8,452 -> 8,521 over the same span, so 147 new parameters
    # carry 69 required ones and the rest are optional -- which is
    # what a module of tuned numerical entry points looks like.
    # 16,837 -> 16,823 and 8,521 -> 8,514 with the ten withdrawn
    # callables: fourteen parameters and seven required ones leave with
    # them. The ratio holds -- these are ordinary helpers, not the tuned
    # numerical entry points the note above describes.
    # 16,823 -> 16,933 on 2026-09-11 with the merge from main and one
    # night's Qt work: 110 parameters on 37 new callables, three apiece,
    # which is what a surface of numerical entry points and small
    # dataclasses looks like. Required rises 8,514 -> 8,584 over the same
    # span, so 110 new parameters carry 70 required ones -- the same ratio
    # the OPS note above records, and the reason that ratio is worth
    # keeping in view: a surface whose new parameters were nearly all
    # REQUIRED would be one that had stopped taking defaults seriously.
    # 16,933 -> 17,058 and 8,584 -> 8,662 on 2026-09-11: 125 parameters on
    # 47 new callables, 78 of them required. Between two and three apiece,
    # which is what a surface of small dataclasses and module-level helpers
    # looks like. The required share is 62%, close to the ratios above --
    # the reason to keep that ratio in view is unchanged: a surface whose
    # new parameters were nearly all REQUIRED would be one that had stopped
    # taking defaults seriously. All 78 are documented, which is why
    # `test_no_new_undocumented_required_public_parameters` does not move.
    # 17,063 -> 17,064: `border_rules_agree(db_path)` takes exactly one
    # parameter, so this moves by one alongside the callable count. A
    # parameter total that moved WITHOUT the callable count moving would
    # mean an existing signature changed, which is a different event.
    # 17,063 -> 17,192 on 2026-09-13, +129, AND THIS ONE DID NOT TRACK THE
    # CALLABLE COUNT -- which is the event the note above says to look for.
    # The 63 new Map Barcodes callables carry 127 parameters between them.
    # The other two are a signature change to callables that already existed:
    #
    #     spacr.sequencing.paired_read_chunked_processing  +barcode_set
    #     spacr.sequencing.single_read_chunked_processing  +barcode_set
    #
    # Both optional, which is why the REQUIRED sum below moves by exactly the
    # 86 the new callables bring and not by 88. Measured by diffing per-symbol
    # parameter sets against 5a2825f67, not inferred from the totals: +129
    # against +127 is a two-parameter discrepancy that a total alone reports
    # as an unremarkable increase.
    # 17,192 -> 17,293 on 2026-09-14, +101 -- AND ONLY 99 OF THOSE COME FROM
    # THE 45 NEW CALLABLES. The other two are `row_offsets`, added to the
    # EXISTING `spacr.ops_layout.WellLayout` and
    # `spacr.ops_phenotype.phenotype_site_map` by 372. Diffing per-symbol
    # parameter sets says so; the total alone reports +101 as an unremarkable
    # increase and cannot distinguish 101 arrivals from 99 arrivals and two
    # existing signatures widening. Both are optional, which is why the
    # REQUIRED sum below moves by exactly the 60 the new callables bring.
    # 17,293 -> 17,295 on 2026-09-14, +2, and NOT from the two dunders item
    # 368 documented -- those move the API surface, not this inventory. Both
    # are `spacr.qt.settings_pack.PackReport` gaining the fields `elsewhere`
    # and `source` (item 317). Established by line-differencing the digest
    # below against origin/nightly: +0 / -0 symbols and exactly ONE existing
    # line changed, that one. Both fields carry defaults, so the required
    # sum below does not move -- the same asymmetry 372's `row_offsets`
    # produced, and the reason the two sums are counted apart.
    # 17,295 -> 17,296 on 2026-09-15, +1, and again NOT a new callable: 410
    # adds the field `channel_scale` to the EXISTING
    # `spacr.embeddings.EmbeddingSpec`. Line-differencing the digest below
    # against 410's parent, 75dfdcae8: +0 / -0 symbols and exactly ONE
    # existing line changed, that one. The field defaults to None, so the
    # required sum below stays at 8,815.
    # 17,296 -> 17,297 on 2026-09-15, +1, and not from 410: item 333 gave the
    # EXISTING `spacr.qt.widgets.live_preview.LivePreviewPanel` a `module`
    # parameter (default ""), so the preview can resolve the model the way the
    # module's own run does. It landed on nightly after 410's pin was taken.
    # Optional, so the required sum below does not move.
    # 17,297 -> 17,300 on 2026-09-15, +3, AND ONLY TWO COME FROM THE NEW
    # CALLABLE: `mark_to_start_on(shape, fallback_mark)` (293). The third is
    # 317 giving the EXISTING `AppScreen.apply_settings_that_came_with` a
    # keyword-only `pack_folder=None`, so a cached example reads the shipped
    # pack before the plate's own `settings/` folder. PROVED BY SUBTRACTION on
    # the inventory: without the symbol the sum is 17,298, and without the
    # symbol AND `pack_folder` it is 17,297, the previous pin.
    # 17,300 -> 17,331 on 2026-09-15, +31: +27 from 372's six arrivals and
    # +4 from its four changed signatures -- WellLayout swaps row_offsets
    # for half_tile (0), round_well_layout gains half_tile (+1),
    # phenotype_site_map trades sbs_sites and row_offsets for sbs_centres,
    # anchors and tile_shape (+1), call_reads gains normalise and gpu (+2).
    # 17,331 -> 17,174 on 2026-09-15, -157, all of it on the 19 deleted
    # lines: the old OPS engine's callables and the three stitcher defaults.
    # 17,174 -> 17,181 on 2026-09-15, +7, and FIVE come from the new callable:
    # `SearchThresholds`' five fields. The other two are the EXISTING
    # `search_barcodes` and `iter_barcode_search` each gaining a keyword
    # `thresholds=None`. Every one of the seven carries a default, so the
    # required sum below does not move. Established by diffing every symbol's
    # parameter tuple against origin/nightly df1216b3f: those three symbols
    # differ and no other does.
    # 17,181 -> 17,228 on 2026-09-15, +47, all of it on the 13 new lines:
    # InstallRecord 13, RemovalReport 4, find_old_installs 1,
    # remove_install 4, run_update_sequence 7, start_update_helper 7
    # (416: 36) and download_make_masks_example 3,
    # install_test_data_button 1, is_present 1, listed_files 1,
    # load_the_test_data 3, make_masks_example_folder 0, open_the_test_data 2
    # (412: 11). Subtracted, 17,181.
    # 17,228 -> 17,225 on 2026-09-16 for 418: the existing
    # `spacr.utils.merge_split_objects` drops five optional parameters
    # (intensity_merge, intensity_split, intensity_threshold,
    # min_watershed_distance, minimum_area_to_split) and gains the two
    # keyword-only bounds min_intensity=0 and max_intensity=0. Compared every
    # inventory row with f7df13e93 (/tmp/spacr-publish.tDTL40): +0/-0 symbols,
    # exactly that one changed row, and no required/variant/category changes.
    # Restoring its complete baseline row also restores the 17,228 total.
    # 17,225 -> 17,883 on 2026-09-20, the parameters of the 349 new
    # callables; see the note at the inventory total.
    # 18,311 -> 18,315 on 2026-09-21, +4, all optional keywords on existing
    # callables, none a new callable: build_hyperparam_card and
    # build_timelapse_preview_card gain panel_later=False,
    # install_refresh_button gains panel_getter=None, and PreviewSpec gains
    # the field fill="" -- the hidden panels a module now builds when their
    # card is first shown. The required sum below does not move.
    # 18,315 -> 18,318 on 2026-09-21, +3, all optional, none a new callable
    # (424: dedup, conflict, text layer): Paper gains doi_from=None,
    # Annotation gains conflict_terms=[], figures_in_folder gains
    # text_layer=None. Diffed row by row against bfb2c7d99 with this file's
    # own _public_callables: those three rows differ, no symbol is added or
    # removed, and the required sum does not move.
    # The three organism callables add eight parameters, five required.
    # 18,948 -> 19,080 on 2026-09-25: the 109 new callables' parameters, less
    # render_cellprob's, plus nine optional keywords on eight existing rows
    # (named at the digest below). 19,080 -> 19,100 after the rebase: the ten
    # new callables' parameters plus seven optional ones (Chain's log,
    # log_gain, percentile_clip/high/low and sqrt; detect_chain.prepare's strict).
    # 19,100 -> 19,194 with the 47 from 03a02c3b8 plus seven optional
    # keywords on existing rows (named at the digest below).
    # 19,194 -> 19,260 and 9,896 -> 9,929 required on 2026-09-25: item 523
    # plus nightly b315c0342's unpinned rows.
    # 19,260 -> 19,279 with item 528: its eleven callables' parameters plus
    # write_contribution's optional `notes`.
    # 19,279 -> 19,385 on 2026-09-26 against 4f6c58418: +96 on the 59 new
    # callables (474's three included), -3 with prerun's two retired diameter
    # helpers, +13 optional keywords on ten existing callables (named at the
    # digest below).
    # 19,385 -> 19,444 on 2026-09-26, +59, all on item 545's eighteen
    # roi_callables; no existing signature changed.
    # 19,444 -> 19,445 on 2026-09-26 with item 541: infection_report's
    # optional `monolayer_filter` keyword.
    # 19,445 -> 19,446 with item 588's mask_engine.fill_label_holes.
    # 19,446 -> 19,522, +76 on 2026-09-26: the parameters of item 570's 25
    # hit-scoring callables and build_plates' new `outline` keyword.
    # 19,522 -> 19,537, +15, the parameters of items 544 and 573's four:
    # start_blinding 4, unblind 2, lock_analysis 6, check_analysis_lock 3.
    # 19,537 -> 19,538 with item 572: save_figure's optional keyword-only
    # `integrity`; no new callable, and the required sum does not move.
    # 19,538 -> 19,539 with item 543: the IlluminationField dataclass
    # constructor gained the optional `darkfield` field (none required).
    # 19,539 -> 19,540 with item 554: SpotDetectorCombo's optional
    # `spotiflow_readiness` keyword; no new callable.
    # 19,540 -> 19,542 with item 07 on 2026-09-27: build_run_summary
    # and write_run_summary each gain optional `fit_designs`; no required
    # parameter or callable changes. Full-inventory subtraction proof is
    # recorded in features/data/411_api_delta4_07_53_2026-09-27.json.
    # 19,542 -> 19,672 on 2026-09-28, +130 / -0: the parameters of item
    # 593's 58 new callables (folder_consolidation, channel_sorting and
    # qt.widgets.channel_sort_dialog); no existing signature changed.
    # 593, 2026-09-28: +4 for the RGB/z-stack conversion (build_plan and
    # prepare_plan take convert; PlanRow.convert, SortPlan.convertible).
    # 591-592, 2026-09-28: +1 net, preferences.get/set_object_grid_enabled
    # gone and the object grid's filter-row and alpha-heading methods added.
    # 600, 2026-09-29: +26, item 600's eleven callables and build_plan's
    # new masks= argument.
    # 573, 2026-09-30: +4, all optional: lock_analysis's gates=, models=
    # and pipelines=, and check_analysis_lock's gates=; no new public
    # callable and no required parameter.
    # 19,707 -> 19,708 on 2026-09-30 with item 76: plot_image_mask_overlay's
    # optional `organelle_channels`; no new callable, none required.
    # 19,708 -> 19,709 on 2026-09-30 with item 605: the RuntimeControls
    # dataclass gains the optional `magnifier_size` field; no new callable,
    # none required.
    # 426, 2026-09-30: +2, train_timeflows gains optional lr_schedule and
    # consistency_weight; no new callable, the required sum does not move.
    # 2026-10-02: 19,845 - 19,844 = 1 optional bleach_correction parameter
    # on analyze_calcium_oscillations; no new callable or required parameter.
    # 2026-10-04 item 566: 19,847 - 19,845 = 2 optional keyword parameters,
    # window= and threshold= on object_distances.local_maxima; no new
    # callable or required parameter.
    # 2026-10-04 item 641: 19,849 - 19,847 = 2 optional read_now= parameters
    # on home.RecentRunsPanel and home.TotalsPanel; no new callable or
    # required parameter.
    # 2026-10-10 item 684: 19,864 - 19,859 = 5: snap_window's edge and
    # screen, set_click_ripples' enabled, and optional theme= on
    # preferred_motion and get_ambient_density.
    # 2026-10-10 items 672/673: 19,906 - 19,864 = 42, the parameters of the
    # 23 new editable-volume callables plus GateEditorSettings' optional
    # anchor_density= and show_anchors=.
    # 2026-10-11 item 690: 19,920 - 19,906 = 14, the parameters of its ten
    # TEM callables.
    # 2026-10-11 F534: 19,921 - 19,920 = 1, PlateObject's optional label=
    # (the kept observation's label in its window); no new callable or
    # required parameter.
    # 2026-10-12 Preferences Apply: 19,923 - 19,921 = 2, the optional
    # keyword in_slices= on apply_preferences_to_app and
    # apply_stylesheet_per_window; no new callable or required parameter.
    # Item 701 validates its three optional queue names separately, then
    # replays the prior rows above; no callable or required parameter arrived.
    # 2026-10-15 N673 napari True 3D: 19,924 - 19,923 = 1, the optional
    # keyword channels= on VolumeMaskSession; no required parameter.
    # Item 700, 2026-10-15: 19,924 -> 19,897, the 27 parameters of the 23
    # retired setup callables.
    # N673 wgpu, 2026-10-16: 19,898 - 19,897 = 1, install_profile.write_profile's
    # optional keyword without_wgpu=; the new callables are in their contract.
    # 2026-10-19: -1, FoldButton.paintEvent's event.
    # Item 600, 2026-10-19: 19,897 -> 19,885, the 12 parameters of
    # ChannelSortDialog's and RegexWindow's retired callables.
    # 2026-10-25 c4575d4af: 19,886 - 19,885 = 1, host_pages' optional keyword
    # mark_now=; no new callable or required parameter.
    # 2026-10-31: 19,886 -> 19,901, +15 parameters of the eight callables
    # added above (event, labelled, keep_wrapped_height, stack_when_narrow,
    # drawing_in_steps, eventFilter, changeEvent and showEvent).
    # 2026-11-01 items 748/749: 19,901 -> 19,908, +7: LabelsLayer's optional
    # color= and contour=, the optional background= of GateEditorPanel.run_cluster,
    # GateEditorScreen.save_graph and GateEditorScreen.reduce_to_components, and
    # the new run_cluster_in_background(ask=) and save_graph_in_background(*_checked).
    # 2026-11-03 item 749: 19,908 -> 19,911, +3: SectionHeader.set_open(is_open),
    # SectionHeader.event(event) and SectionHeader.paintEvent(event).
    # 2026-11-05 items 791, 770, 771: 19,911 -> 19,988, +77: the 69 parameters
    # of sp_stats.flag_degenerate_features, batch_correction.spherize_features
    # and .harmony_embedding and the fourteen spacr.division_analysis
    # functions, and correct_batch_effects' eight new optional tvn_* and
    # harmony_* keywords (tvn_method, tvn_scope, tvn_epsilon,
    # tvn_n_components, tvn_center_batches, harmony_n_components,
    # harmony_theta, harmony_seed).
    # 2026-11-05 OPS decode yield: 19,988 -> 19,990, +2: AlignedField.spot_replaced
    # and the channel_mode keyword of align_field.
    # 2026-11-06 item 773: 19,990 -> 19,994, +4: IlluminationField.correct_window's
    # window, channels, y0 and x0.
    # 2026-11-06 item 816: 19,994 -> 20,227, +233: the parameters of the 42
    # new spacr.assay_report and spacr.assay_panels callables and the new
    # keywords of the assay panel functions they extend.
    # 2026-11-06 items 781-785 and 836: 20,227 -> 20,231, +4 optional keywords
    # of the classifier training, cross-validation and crop loading callables.
    # 2026-11-07 integration of items 769 and 772: 20,231 -> 20,251, +20 as
    # counted here. The merged tree adds 24 source parameters: per_cell_table
    # (3) and export_per_cell (7) for item 769; generate_loaders' seven
    # crop-scaling, input-statistics and preprocessing-contract keywords,
    # save_and_add_image_to_grid's crop_format and marker, CustomCellClassifier's
    # image_size and in_channels, TorchModel's in_channels, CropSpec.raw and
    # stamp_crop_folder's extra for item 772; the arrival validators above
    # account for the rest separately.
    # 20,251 -> 20,359 on 2026-11-09: item 873's 21 decode callables.
    # 20,359 -> 20,396 on 2026-11-09: items 876 and 877's 7 functions.
    # 20,396 -> 20,422 on 2026-11-09: item 878's 6 functions.
    # 2026-11-10: 20,422 -> 20,254, 10,483 -> 10,372 and the digest below,
    # the 873/876/877/878 callables now checked by the paper items' arrival
    # contract (871_911_bmc_paper_items_api_arrivals_2026-11-09.json).
    # 2026-11-13 item 931: 20,254 -> 20,255, the optional `blend` keyword of
    # spacr.ops_compose.compose_window (feathered tile blending).
        # 20,255 -> 20,258 on 2026-11-13: item 932's align_field gains the
    # optional precision, backend and registrations (all defaulted, so the
    # required total below does not move).
    # 20,258 -> 20,264 on 2026-11-13: item 937's optional `level` and
    # `defaults` of spacr.merge_tables.aggregation_for, `defaults` of
    # aggregation_plan and the `defaults` field of MergePolicy, and item 936's
    # optional `precision` of spacr.ops_register.phase_correlate and
    # `edge_workers` of spacr.ops_stitch.stitch_well (all defaulted).
    # 20,264 -> 20,265 on 2026-11-14: item 938's optional `progress_share` of
    # spacr.object.generate_cellpose_masks_sam (defaulted), the serial mask
    # path's per-batch progress lines.
    # 20,265 -> 20,262 on 2026-11-18: item 987 removed the `keep_npz` keyword of
    # spacr.pipeline_v2.run_v2 and the `keep_npz` and `npz_dir` keywords of
    # spacr.pipeline_v2.stream_masks_from_stack (the scratch NPZ is gone).
    # 20,262 -> 20,259 on 2026-11-19 (rule 41): CustomCellClassifier drops its
    # accepted-but-ignored pathogen_channel, use_attention and dropout_rate
    # (all defaulted, so the required total below does not move).
    # 20,259 -> 20,260 on 2026-11-20 (landing train 5): the optional `preferences`
    # keyword of spacr.plot.save_figure (figprefs), figures of runs outside the GUI.
    # 20,260 -> 20,262 on 2026-11-20 (landing train 5): items 983/984's optional
    # `ngff_version` and `shards` of spacr.ome_zarr.write_ome_zarr (both defaulted).
    # 20,262 -> 20,267 on 2026-11-21 (landing train 7, item 986 P): the optional
    # `load_field` keyword of spacr.illumination.estimate_illumination,
    # illumination_qc, prepare_illumination_correction, prepare_illumination_model
    # and spacr.intensity_rescale.build_plate_plan (defaulted; the 933/983
    # contracts cover the other three new keywords).
    # 20,267 -> 20,273 on 2026-11-21 (item 1007 lane A, NGFF 0.6): the optional
    # `discrete` and `long_name` fields of spacr.ome_zarr.Axis, the optional
    # `coordinate_systems` and `transformations` fields of OmeZarrImage, and the
    # optional `coordinate_systems` and `coordinate_transformations` keywords of
    # spacr.ome_zarr.write_ome_zarr (all defaulted).
    # 2026-11-21 (1007 lane C): PlateWriter gains optional registration,
    # checked by the 983/C arrival binding above and projected out of this
    # inventory. The measured public parameter sum stays at 20,273.
    # 20,273 -> 20,276 on 2026-11-22 (pilot on landing train 8): item 1002's `strict` of
    # spacr.cli.resolve_settings and `settings`, `app` of spacr.settings.unknown_setting_keys.
    # 20,276 -> 20,227 on 2026-11-24 (unified-store step S6): the parameters of
    # the 20 retired Browser handles (ReadOnlyDb, WritableDb, build_update).
    # 20,227 -> 20,228 on 2026-11-24 (landing L3, merge 8): the optional `n_tests`
    # of spacr.multiple_testing.adjust_p_values, the one FDR/Holm adjustment.
    # 20,228 -> 20,232 on 2026-11-24 (landing L5), all defaulted: `metric` of
    # spacr.ops_clusters.gene_graph, `n_iterations` of leiden_partitions and
    # `zero_sd` of spacr.ops_tvn.batch_mean_sd (merges 6, 10 and B19), and
    # `mmap` of spacr.ops_run_infra.FieldStager.load (ph_segment streaming).
    # 20,226 -> 20,232 on 2026-12-26 (train 1670, items 1249 and 1271), all defaulted: `plane_boxes`
    # of spacr.ops_cycles.AlignedField, `interpolation` of align_field, `robust` and `rejected` of
    # spacr.ops_solve.solve_placements, `rejected_edges` of spacr.ops_stitch.StitchedWell and
    # `robust` of stitch_well.
    # 20,232 -> 20,233 on 2026-12-27 (item 1276): the optional field `backend` of
    # spacr.ops_cycles.AlignedField.
    assert sum(len(item.parameters) for item in callables) == 20233
    # 8,665 -> 8,666: `db_path` has no default, so the one new parameter is
    # also a required one and both parameter sums move by the same one.
    # 8,669 -> 8,755, +86, all of it from the new callables: `barcode_set`
    # has a default on both sequencing functions, so neither is required.
    # 8,755 -> 8,815, +60, and ALL 60 come from the new callables -- the two
    # `row_offsets` parameters 372 added to existing signatures both carry a
    # default, so they move the parameter sum above and not this one. That
    # asymmetry is the check: an optional parameter that moved this number
    # would be a required one, and a different event.
    # Unmoved on 2026-09-15 by 410's `EmbeddingSpec.channel_scale`, which has
    # a default -- measured, not assumed: 8,815 at 75dfdcae8 and after 410.
    # 8,815 -> 8,817 on 2026-09-15, +2: both of `mark_to_start_on`'s
    # parameters are required. 317's `pack_folder` defaults to None, so it
    # moves the parameter sum above and not this one -- subtracting the symbol
    # alone returns 8,815.
    # 8,817 -> 8,833 on 2026-09-15, +16: +15 from 372's arrivals and +1
    # from phenotype_site_map, whose required sbs_sites became the
    # required pair sbs_centres and anchors.
    # 8,833 -> 8,812 on 2026-09-15, -21, likewise all on the deleted lines.
    # 8,812 -> 8,830 on 2026-09-15, +18, likewise all on the new lines:
    # InstallRecord 4, RemovalReport 1, remove_install 1,
    # run_update_sequence 1, start_update_helper 2 (416: 9) and
    # download_make_masks_example 3, install_test_data_button 1,
    # is_present 1, listed_files 1, load_the_test_data 1,
    # open_the_test_data 2 (412: 9); find_old_installs and
    # make_masks_example_folder have no required parameter. Subtracted, 8,812.
    # 8,830 -> 9,214 on 2026-09-20, moving with the parameter total
    # above.
    # 9,751 -> 9,833 on 2026-09-25, +82, all from the new callables; the
    # eight changed rows gained optional keywords only. 9,833 -> 9,840 after
    # the rebase, +7, all from the ten new callables.
    # 9,840 -> 9,896, +56, all from the 47 new callables.
    # 9,929 -> 9,935 with item 528: masks_dataset_target's name,
    # pair_images_and_masks' two folders, pairs_match's report,
    # read_label_mask's path and ContributeMasksDialog.use's source.
    # 9,935 -> 9,991 on 2026-09-26 against 4f6c58418: +59 on the new
    # callables, -2 with the retired diameter helpers, and -1 because
    # model_share.contribute's `token` is no longer required.
    # 9,991 -> 10,016 on 2026-09-26, +25, all on item 545's eighteen.
    # 10,016 -> 10,017 with item 588's mask_engine.fill_label_holes.
    # 10,017 -> 10,049, +32, all on item 570's 25 hit-scoring callables.
    # 10,049 -> 10,056, +7, the required ones among them.
    # 10,056 -> 10,126 on 2026-09-28, +70, all on item 593's 58 callables.
    # 591-592: +1 required, with the +1 parameter above.
    # 600, 2026-09-29: +6 required, with the +26 parameters above.
    # Item 684: +2 required, snap_window's edge and set_click_ripples' enabled.
    # 672/673, 2026-10-10: +23 required, all on the 23 new callables; the
    # two GateEditorSettings fields carry defaults.
    # 2026-10-11 item 690: +12 required, the ten TEM callables' parameters
    # without defaults (the two loaders' ask= and folder= have them).
    # 2026-10-15 item 700: -18 required, those of the retired setup callables.
    # 2026-10-19: -1 required, FoldButton.paintEvent's event.
    # 2026-10-19 item 600: -5 required, those of ChannelSortDialog's and
    # RegexWindow's retired callables.
    # 2026-11-03 item 749: +3 required, the one parameter of each new
    # SectionHeader callable (is_open, event, event); none has a default.
    # 2026-11-05 items 791, 770, 771: +34 required, the parameters without a default of the
    # same seventeen functions.
    # 2026-11-06 item 773: +2 required, IlluminationField.correct_window's window and channels.
    # 2026-11-06 item 816: 10,284 -> 10,377, +93 required, the parameters
    # without a default of the 42 new recruitment-report callables.
    # 2026-11-07 item 772: 10,377 -> 10,372, -5 required: CustomCellClassifier's
    # num_classes, pathogen_channel, use_attention, use_checkpoint and
    # dropout_rate now have defaults (model_type='custom').
    # 10,372 -> 10,373 on 2026-11-21 (item 1002): `settings` of spacr.settings.unknown_setting_keys has no default.
    assert sum(len(item.required_parameters) for item in callables) == 10325
    # Moved again 2026-09-15 for 333's `LivePreviewPanel.module`, proved by
    # subtraction on the full inventory: without that one parameter the digest
    # is 5b30fe1f... (410's pin, byte for byte); without it AND 410's
    # `EmbeddingSpec.channel_scale` it is 3714f4a1..., the pin before 410.
    # Moved again 2026-09-15 for 293 and 317, proved by subtraction on the
    # full inventory. Dropping `spacr.graph_types.mark_to_start_on` alone gives
    # 7728c1ef..., which is NOT the pin: one existing line also changed,
    # `AppScreen.apply_settings_that_came_with`, whose `parameters` and
    # `accepted_documented_parameters` gained `pack_folder` (its
    # `required_parameters` did not). Taking `pack_folder` back out of that
    # line as well returns 3476522c..., the previous pin, byte for byte. So the
    # move is one new function and one optional keyword on an existing method,
    # and nothing else among 8,696 symbols changed.
    # Moved 2026-09-15 for 412 and 416, proved by subtraction on the full
    # inventory: dropping the 13 new lines (spacr.qt.make_masks_demo's seven
    # functions, spacr.install_cleanup's four and its two dataclasses)
    # returns 2494eb63..., the previous pin, byte for byte. No existing line
    # changed.
    # Moved 2026-09-16 for 418, PROVED against f7df13e93 using the same
    # source-derived _public_callables helper on both trees. Replacing only
    # merge_split_objects' full current row with its baseline row restores
    # 6bb6e91888a29f1795a6af5a4fc180682b9735a21582dd8432ca5b44cf736802
    # exactly. Both parameters and accepted_documented_parameters changed;
    # its sole required parameter remains mask_src. All other 8,697 rows,
    # 8,705 variants and 8,830 required parameters are unchanged.
    # Moved 2026-09-21 for 424 by the three optional parameters named at
    # the parameter total above (Paper.doi_from, Annotation.conflict_terms,
    # figures_in_folder's text_layer); against bfb2c7d99, whose digest is
    # 3b46c411..., no other row differs.
    # Moved 2026-09-26 for item 570, proved by subtraction: dropping its 25
    # hit-scoring rows (sp_stats, figures.plates.score_ramp and four
    # ControlChartScreen methods) and build_plates' new `outline` keyword
    # returns ca41ade6..., the 541+588 pin, byte for byte. The required
    # total moves 10,017 -> 10,049 with those rows' 32 required parameters.
    # Moved 2026-10-19 (was bb271d75...): FoldButton.paintEvent, one
    # method with one required `event`, is retired; no other row changed.
    # Moved 2026-10-31 (was 0514b808...): the eight callables added since
    # 2026-10-29 -- stack_when_narrow, flow.labelled, flow.keep_wrapped_height,
    # model_zoo_picker.drawing_in_steps, MakeMasksScreen.showEvent,
    # SettingsSearchBar.event, PairedFileTableWidget.eventFilter and
    # Toggle.changeEvent; no existing row changed.
    # Moved 2026-11-13 for item 932 (was 530b264e...): spacr.ops_cycles.align_field's
    # three new optional parameters (item 932); the parameter total above
    # moves by the same three and the required total does not.
    # Moved 2026-11-19 (was 6e569df7...): CustomCellClassifier drops its three
    # ignored optional parameters under rule 41, the parameter total above
    # moves by the same three and the required total does not.
    # Moved 2026-11-21 (was 361a1012...): item 1002 adds spacr.settings.unknown_setting_keys and the optional `strict` of spacr.cli.resolve_settings.
    # Moved 2026-11-24 on the landing L3 stack (was 565ced55...): merge 8's optional
    # `n_tests` of spacr.multiple_testing.adjust_p_values, counted in the
    # parameter total above; the new L3 callables are projected out by
    # tests/l3_api_hooks.py.
    # Moved 2026-12-27 (was b9d72159...): the optional field `backend` of
    # spacr.ops_cycles.AlignedField (item 1276); compared row by row with 80e0f92fb6, no other row differs.
    assert _sha256_lines(
        f"{item.symbol}\0{item.category}\0{item.exposure}\0"
        f"{','.join(sorted(item.parameters))}\0"
        f"{','.join(sorted(item.required_parameters))}\0"
        f"{','.join(sorted(item.accepted_documented_parameters))}\0"
        f"{int(item.accepts_arbitrary_keywords)}\0"
        f"{item.variant_count}\0{item.docless_variant_count}\0"
        f"{item.constructor_prose_variant_count}"
        for item in callables
    # Moved with the counts above, 2026-09-11. The digest covers every
    # symbol's category, exposure, parameter names and variant counts, so
    # 37 new callables move it whatever else stays still -- which is the
    # point: it is the assertion that catches a required parameter becoming
    # optional without any count changing.
    #
    # Moved again 2026-09-12, and this time the move was PROVED to be the
    # one arrival rather than assumed. Recomputing the digest over the
    # inventory with `spacr.infection.border_rules_agree` removed returns
    # 1dfbc784... -- the previous pin, byte for byte. So nothing else in
    # 8,585 symbols changed category, exposure, parameter names or variant
    # counts, which is exactly what a bare hash bump cannot tell anybody.
    # That subtraction is cheap and is the right way to move this line.
    #
    # Moved again 2026-09-12 for 364's two resolvers, and proved the same
    # way: the digest recomputed without `split_role_setting` and
    # `surviving_setting_name` returns 28dea135..., the previous pin, byte
    # for byte. Nothing else among 8,587 symbols moved.
        #
    # Moved again 2026-09-13 for Map Barcodes, and PROVED the same way
    # rather than bumped. The digest recomputed over the 8,588 baseline
    # symbols -- the 63 arrivals dropped and the two changed lines restored
    # to their 5a2825f67 form -- returns d21a9ee1..., the previous pin, byte
    # for byte. So the whole move is those 63 plus `barcode_set` on the two
    # sequencing functions, and nothing else among 8,588 symbols changed
    # category, exposure, parameter names or variant counts.
    #
    # THE FIRST SUBTRACTION I TRIED DID NOT MATCH, and the reason is worth
    # keeping: I restored `parameters` on the two sequencing functions and
    # forgot `accepted_documented_parameters`, which gained `barcode_set`
    # too because the docstrings were updated in the same commit. A digest
    # that failed to match would have read as "something unexplained moved"
    # when what had actually moved was my reconstruction. Subtract using the
    # recorded baseline LINE, not a field-by-field rebuild of it.
    # REGENERATED 2026-09-20 with the counts above, all of which rose
    # and none of which fell. What this digest is for is unchanged: a
    # row that changes without any count changing still moves it.
    #
    # Moved 2026-09-21 for the hidden panels built on first show, PROVED by
    # subtraction on the full inventory against origin/nightly f76e0ecd2:
    # no symbol arrived or left, exactly four rows changed -- PreviewSpec,
    # build_hyperparam_card, install_refresh_button and
    # build_timelapse_preview_card, each gaining one optional keyword --
    # and restoring those four baseline rows returns 8215ebec..., the
    # previous pin, byte for byte.
    # 474: subtracting its two constructors and eventFilter reproduces ac7e2d1f.
    # 2026-09-23: seven inference/cursor/help/schema functions and eight
    # optional apply_model parameters. Removing those seven and restoring
    # the old apply_model row reproduces 1502c4b5 exactly; see the incoming
    # documentation receipt for the complete before/after rows.
    # Removing twelve preview/montage arrivals and restoring montage.load's
    # prior row exactly reproduces 99126a21. Complete rows are recorded in
    # features/data/411_host_preview_montage_api_2026-09-23.json.
    # Moved 2026-09-25 (items 502-513): dropping the 109 new rows, restoring
    # plaque_preview.render_cellprob and the prior rows of eight callables
    # that gained optional keywords returns 641a73d4..., the previous pin.
    # The eight: retrain_round (rejections), SaveWorker.submit (column),
    # ConsolePanel (chat, follow_log), PreviewRequest (cellprob_maps),
    # install_backend (watch), OverlayStyle (box_thickness), and
    # adjust_cell_masks / process_mask_file_adjust_cell (output_folder).
    # After the rebase on b84c3441c: dropping the ten new rows and restoring
    # the prior Chain and detect_chain.prepare rows returns 0d958ae7....
    # On 03a02c3b8: dropping its 47 new rows and restoring seven rows that
    # gained optional parameters (FilterRemoval.failed; filters on
    # filter_objects, filter_report, merge_split_objects; default_shut,
    # FoldSection.folded, make_foldable's shut_by_default) returns b172b5c6....
    # Item 523 on 2026-09-25, measured after merging nightly b315c0342 (whose
    # 503/507/525/526 rows were unpinned there): dropping those rows and
    # 523's returns ac7eb37a....
    # Item 528 on 2026-09-25 (was 79352d36...): its eleven new rows and
    # write_contribution's optional `notes`.
    # 2026-09-26 on nightly 88a0ee002 (was 1623279d..., 4f6c58418's own
    # digest): dropping the 59 new rows, restoring prerun.diameter_panel and
    # install_diameter_panel, and restoring the prior rows of eleven
    # callables returns 1623279d... byte for byte. The eleven gained optional
    # keywords (ExplainCvPanel.run_analysis and fit_surrogate:
    # importance_methods, shap_explainer; render_figure_to_png: for_print,
    # write_pdf; fractal_cascade.render_into: samples; fractal_travel
    # Settings: supersampling; PreviewRequest: source_path;
    # MeasurementComparePanel: results; read_run_tables: progress;
    # suggest_from_scores: withhold_rejected; ctc_pairs: gaps) or, for
    # model_share.contribute, made `token` optional.
    # Moved 2026-09-26 for item 545, proved by subtraction: dropping its
    # eighteen roi_callables rows returns d6171327..., the previous pin,
    # byte for byte.
    # Item 541 on 2026-09-26 (was 82154dd9...): infection.infection_report
    # gained the optional keyword monolayer_filter.
    # Moved again 2026-09-26 for item 588, proved by subtraction: dropping
    # the one new row, spacr.qt.mask_engine.fill_label_holes, returns
    # 82154dd9..., item 545's pin above, byte for byte. With 541's
    # monolayer_filter and 588's fill_label_holes together: ca41ade6...
    # Moved 2026-09-26 for items 544 and 573, proved by subtraction:
    # dropping the four new spacr.run_journal rows (start_blinding, unblind,
    # lock_analysis, check_analysis_lock) returns b3b92a26..., the previous
    # pin, byte for byte.
    # Item 572 on 2026-09-26 (was 28984a97...): spacr.plot.save_figure
    # gained the optional keyword-only `integrity`.
    # Moved 2026-09-27 for item 543 on top of 572 (was 18d2977b...): the
    # IlluminationField dataclass constructor gained the optional darkfield.
    # Moved 2026-09-27 for item 554 (was 305e0422...): SpotDetectorCombo
    # gained the optional `spotiflow_readiness` keyword.
    # Moved 2026-09-27 for item 07: removing only `fit_designs` from
    # parameters and accepted_documented_parameters on build_run_summary
    # and write_run_summary restores 6cb9955461... byte for byte across
    # all 9,837 rows; source signatures at b38aea05b^ prove both additions
    # are optional. All other inventory fields remain unchanged.
    # Moved 2026-09-28 for item 593, proved by subtraction: dropping the rows
    # of spacr.channel_sorting, spacr.folder_consolidation and
    # spacr.qt.widgets.channel_sort_dialog restores bafdafefba5a... byte for
    # byte; no existing row changed.
    # Moved 2026-09-28 for items 591-592: preferences.get/set_object_grid_
    # enabled removed, the object grid's filter-row methods and Section's
    # alpha-heading method added.
    # Moved 2026-09-29 for item 600: spacr.drop_classification and
    # spacr.qt.widgets.organize_for_measure added, and build_plan
    # gained masks=.
    # Moved 2026-09-30 for item 573 (was fb9b71fe...): lock_analysis gained
    # the optional gates=, models= and pipelines=, check_analysis_lock the
    # optional gates=; no row added or removed.
    # Moved 2026-09-30 for item 76 (was bb1c78a9...): plot_image_mask_overlay
    # gained the optional organelle_channels=; no other row changed.
    # Moved 2026-09-30 for item 605 (was a77bd8d1...): the RuntimeControls
    # dataclass constructor gained the optional magnifier_size=; it is the
    # item's only public signature change, and the parameter sum moved by
    # exactly that one.
    # 2026-10-02: removing only timelapse.analyze_calcium_oscillations'
    # optional bleach_correction from parameters and documented parameters
    # restores fdc47f07... exactly; every other inventory row is unchanged.
    # Moved 2026-09-30 for item 426: train_timeflows gained the optional
    # lr_schedule and consistency_weight keywords; no row added or removed.
    # Moved 2026-10-04 for item 566: object_distances.local_maxima gained
    # the optional window= and threshold= keywords; no row added or removed.
    # Moved 2026-10-04 for item 641: home.RecentRunsPanel and
    # home.TotalsPanel gained the optional read_now= keyword; no row added
    # or removed.
    # Moved 2026-10-10 for item 684: rows for MainWindow.snap_window and
    # AmbientWidget.set_click_ripples, and optional theme= on
    # preferred_motion and get_ambient_density; no row removed.
    # Moved 2026-10-10 for items 672/673 (was e477b0f9...): the 23 callables
    # of 672_673_editable_volume_api_arrivals_2026-10-10.json added and the
    # GateEditorSettings constructor gained the optional anchor_density= and
    # show_anchors=; no row removed.
    # Moved 2026-10-11 for item 690 (was 874cc4b1...): the ten callables of
    # 690_tem_api_arrivals_2026-10-11.json added; save_mask's docstring
    # names the pixel size it writes; no signature changed, no row removed.
    # Moved 2026-10-11 for F534 (was 257f39b8...): the PlateObject dataclass
    # constructor gained the optional label=; removing only that field
    # restores 257f39b8... byte for byte. Items 685, 534 and 691 arrive
    # through their dated API contracts and are subtracted above.
    # Moved 2026-10-12 for the Preferences Apply (was 7a471ca0...):
    # apply_preferences_to_app and apply_stylesheet_per_window gained the
    # optional in_slices=; removing only that keyword from those two rows
    # restores 7a471ca0... byte for byte. The new callables arrive through
    # prefs_apply_api_arrivals_2026-10-12.json and are subtracted above.
    # Moved 2026-10-15 for N673 napari True 3D (was 5d9ad4e8...): the
    # VolumeMaskSession constructor gained the optional channels=; the new
    # callables arrive through 673_napari_true3d_api_arrivals_2026-10-15.json
    # and are subtracted above; no row removed.
    # Moved 2026-10-15 for item 700 (was 13e0c16d...): the 23 callables of
    # cli_setup_panel, provider_marks and SetupSlides.provider_status are
    # removed; no surviving callable changed its parameters (apply_choices
    # changed only its return annotation, which the digest does not cover).
    # Moved 2026-10-16 for N673 wgpu (was c52fcfde...): write_profile gained
    # the optional without_wgpu=; the new callables arrive through
    # 673_wgpu_api_arrivals_2026-10-16.json and are subtracted above; no row
    # removed.
    # Moved 2026-10-19 for item 600 (was 592d64d6...): the 14 callables of
    # ChannelSortDialog and RegexWindow are removed; no surviving callable
    # changed its parameters.
    # Moved 2026-10-25 for c4575d4af (was 9bbf3742...): host_pages gained the
    # optional mark_now=; the new callables arrive through
    # 707_background_imports_and_overview_defaults_api_arrivals_2026-10-25.json
    # and are subtracted above; no row removed.
    # Moved 2026-11-01 for items 748/749 (was 8952a997...): LabelsLayer gained
    # the optional color= and contour=; GateEditorPanel.run_cluster,
    # GateEditorScreen.save_graph and GateEditorScreen.reduce_to_components gained
    # the optional background=; run_cluster_in_background and
    # save_graph_in_background arrive with them; no row removed.
    # Moved 2026-11-01 for item 749 (was b5d5c3b2...): the one new row,
    # OrganismScreen.refresh_maturity_visibility, takes no parameter; the
    # counts above move by exactly that row and no other row changed.
    # Moved 2026-11-03 for item 749 (was 01241b81...): the three new rows are
    # dock.SectionHeader.set_open, .event and .paintEvent; the digest over the
    # inventory without them is 01241b81... again, so no other row changed.
    # Moved 2026-11-05 for items 791, 770, 771 (was 09ec3f6d...), checked by
    # diffing the source-derived inventory against nightly 2c5b66b955: the
    # only rows that differ are the seventeen new functions named at the
    # total and correct_batch_effects, whose parameters and accepted
    # documented parameters gained the eight optional tvn_* and harmony_*
    # keywords (its required parameters did not change).
    # Moved 2026-11-05 for the OPS decode yield (was 76fb0596...): the
    # AlignedField constructor gained the optional spot_replaced= and
    # align_field the optional channel_mode=; removing only those two
    # parameters restores 76fb0596... byte for byte; no row added or removed.
    # Moved 2026-11-06 for item 773 (was 918cf204...): the one new row is
    # IlluminationField.correct_window (window, channels, y0, x0); no other
    # row changed.
    # Moved 2026-11-06 for item 816 (was 08aefcc2...): the 42 new rows of the
    # spacr.assay_report and spacr.assay_panels callables, and the assay panel
    # rows whose parameters gained the outlier and axis keywords, and the
    # rows of the training, cross-validation and crop-loading callables that
    # gained optional keywords (items 781-785 and 836).
    # Moved 2026-11-07 for the integrate-1107 merge (was 76c655f4...): the
    # per_cell_table and export_per_cell rows (item 769); generate_loaders,
    # save_and_add_image_to_grid, CropSpec, stamp_crop_folder, TorchModel and
    # CustomCellClassifier, whose parameters gained optional keywords and
    # whose five classifier parameters gained defaults (item 772); and
    # bootstrap_gene_pvalues' null and control_guides (item 851).
    # Moved 2026-11-09 for item 873 (was 4b9f4f7c...): the 21 decode
    # callables of spacr.ops_sbs and spacr.ops_decode, and align_field's
    # new spot-refinement keywords.
    # Moved 2026-11-09 for items 876 and 877 (was dbbf438c...): the seven
    # decode-QC functions of spacr.ops_decode.
    # Moved 2026-11-09 for item 878 (was 5161f08d...): the six comparison
    # functions of spacr.ops_decode.
    # Moved 2026-11-13 for item 931 (was c82380fb...): compose_window's new
    # `blend` keyword (feathered tile blending).
    # Moved 2026-11-13 by the second landing train (was a330e2b5...),
    # re-measured after its last merge: item 937's new `level` and `defaults`
    # of spacr.merge_tables.aggregation_for, `defaults` of aggregation_plan
    # and MergePolicy, items 936/940's phase_correlate `precision` and
    # stitch_well `edge_workers` keywords, and the OPS stage-3 Hybrid profile's
    # changed parameters; new callables are checked by their arrival contracts.
    # Moved 2026-11-14 for item 938 (was 17089b9e...): the optional
    # `progress_share` of spacr.object.generate_cellpose_masks_sam.
    # Moved 2026-11-18 for item 987 (was 6e569df7...): run_v2 and
    # stream_masks_from_stack lost `keep_npz` and `npz_dir`.
    # Moved 2026-11-19 by landing train 3 (was a1e21142...): CustomCellClassifier
    # dropped pathogen_channel, use_attention and dropout_rate (rule 41, the
    # Codex issues branch), merged with item 987's change above.
    # Moved 2026-11-20 for items 983/984 (was 88be4536...): the optional
    # `ngff_version` and `shards` of spacr.ome_zarr.write_ome_zarr.
    # Moved 2026-11-20 by landing train 5 (was 515b2062...): figprefs' optional
    # `preferences` of spacr.plot.save_figure and items 983/984's optional
    # `ngff_version` and `shards` of spacr.ome_zarr.write_ome_zarr.
    # Moved 2026-11-21 by landing train 7 (was 361a1012...): item 986 P's
    # optional `load_field` of five illumination/intensity_rescale planners.
    # Moved 2026-11-21 for item 1007 lane A (was ae0adfd7...): the optional
    # `discrete` and `long_name` of spacr.ome_zarr.Axis, `coordinate_systems` and
    # `transformations` of OmeZarrImage, and `coordinate_systems` and
    # `coordinate_transformations` of spacr.ome_zarr.write_ome_zarr.
    # 2026-11-21 lane C: optional PlateWriter registration is checked by
    # the 983/C arrival binding and projected out above; the measured
    # signature digest stays unchanged (public-inventory test verified).
    # Moved 2026-11-22 for the pilot on landing train 8 (was d2d9fcfe...): item
    # 1002's `strict` of spacr.cli.resolve_settings and spacr.settings.unknown_setting_keys
    # join the 1007 lane A parameters above.
    # Moved 2026-11-24 for unified-store step S6 (was 565ced55...): the
    # parameters of the 20 retired Browser handles (ReadOnlyDb, WritableDb,
    # build_update) leave the boundary; with them, the landing L3 stack's
    # optional `n_tests` of spacr.multiple_testing.adjust_p_values.
    # Moved 2026-11-24 for landing L5 (was 20778323...): the optional `metric`
    # of spacr.ops_clusters.gene_graph, `n_iterations` of leiden_partitions,
    # `zero_sd` of spacr.ops_tvn.batch_mean_sd and `mmap` of
    # spacr.ops_run_infra.FieldStager.load.
    # Moved 2026-12-26 for train 1670 (was b692a282...): the rows of the five callables named
    # at the parameter total above; no other row changed, none added or removed.
) == '59c73f7e136064701632e544314deedefc177e29e81131d11789dedb8447cfc4'
    # Moved 2026-09-15 for `SearchThresholds` and `thresholds`, proved by
    # subtraction on the full inventory on top of origin/nightly df1216b3f.
    # Dropping the one new symbol alone is NOT enough, because two existing
    # lines also changed: `search_barcodes` and `iter_barcode_search`, whose
    # `parameters` and `accepted_documented_parameters` gained `thresholds`
    # (their `required_parameters` did not). Dropping the symbol AND restoring
    # those two lines to the base tree's form returns a80114b9..., the
    # previous pin, byte for byte. So the move is one new dataclass and one
    # optional keyword on two existing functions, and nothing else among
    # 8,685 symbols changed.
    # Moved 2026-09-15 when the old OPS engine was deleted, and PROVED by
    # subtraction: the switch commit's inventory returns b6445699..., the previous
    # pin, and with its 19 deleted lines dropped it returns a80114b9...,
    # this tree's digest, byte for byte. Nothing else changed.
    # Moved 2026-09-15 for 372 PART 14-M and PROVED by subtraction on
    # nightly 3f27b926a: nightly's own inventory returns f59e27a9..., the
    # previous pin, and this tree's with the six arrivals dropped and the
    # four changed lines restored to nightly's form returns f59e27a9...
    # too. Line-differencing the two inventories gives +6 / -0 and exactly
    # four changed lines -- spacr.ops_layout.WellLayout and
    # round_well_layout, spacr.ops_phenotype.phenotype_site_map and
    # spacr.ops_sbs.call_reads -- which the parameter sums above account
    # for. Before the rebase the same move took 3476522c... to 9f3d5e2d....
    # Moved 2026-09-14, and PROVED rather than assumed, the way this file
    # asks: the same digest recomputed over the tree at 49c1189f7 returns
    # 487529aa5a65... byte for byte, which is the value this line carried
    # before. So the apparatus is right and the move is only what changed.
    #
    # Line-level diff against that baseline: +45 / -0, and TWO EXISTING
    # LINES CHANGED -- spacr.ops_layout.WellLayout and
    # spacr.ops_phenotype.phenotype_site_map, both gaining `row_offsets`
    # from 372. That is precisely what this digest exists to catch and no
    # count above reports it on its own: the parameter sum moves, the
    # required sum does not, and the symbol count cannot see it at all.
    #
    # Moved 2026-09-15 for 410, and PROVED by subtraction as above. The same
    # digest recomputed over the tree at 75dfdcae8, 410's parent, returns
    # 3714f4a1... byte for byte, the value this line carried before, so the
    # apparatus is right. Line-level diff against it: +0 / -0 symbols and ONE
    # existing line changed -- `spacr.embeddings.EmbeddingSpec` gaining
    # `channel_scale` in `parameters` and `accepted_documented_parameters`
    # but not in `required_parameters`. The current inventory recomputed with
    # `channel_scale` taken back out of that one line returns 3714f4a1...
    # again, byte for byte. So the whole move is one optional dataclass field
    # and nothing else among 8,696 symbols changed.

    # Fieldless, docless and generated-constructor contracts all remain in
    # scope.  These are named assertions so a future refactor cannot preserve
    # only the headline count while losing the defect classes that motivated
    # the boundary.
    # format_plan was the fieldless example (required `plan`, no :param:).
    # It was documented on 2026-09-25 with every other omission, so there is
    # no fieldless example left; the zero-omission ratchet stands for the
    # class, and this now checks the repaired field is still there.
    assert by_symbol["spacr.align.format_plan"].required_parameters == {"plan"}
    assert "plan" in dict(PARAM_FIELD.findall(
        by_symbol["spacr.align.format_plan"].docstring))
    # WAS ``LayerStack.add_image``, which has since been documented. The
    # example has to be a callable that is STILL docless, or this assertion
    # stops standing for the class of defect it was written for.
    # WAS ``RunRegistry.register``, and ``LayerStack.add_image`` before that.
    # Both have since been documented. The example has to be a callable that
    # is STILL docless, or this assertion stops standing for the class of
    # defect it was written for -- so it moves each time 368 reaches it.
    # THERE IS NO DOCLESS EXAMPLE LEFT, so the assertion inverts.
    #
    # This named a callable that was still docless, as a live example of the
    # defect class the boundary was written for. The example moved four times
    # -- LayerStack.add_image, RunRegistry.register,
    # LinkedSelection.clear_filter, fractal_travel.set_num_threads -- each
    # documented by 368 in turn, and the last of them exhausted the supply.
    #
    # An example that cannot exist is a stronger statement than any example,
    # so it is made directly: every public callable in the package carries a
    # docstring, and a new docless one fails here by name.
    docless_now = sorted(
        item.symbol for item in _public_callables()
        if item.docless_variant_count
    )
    assert docless_now == [], (
        f"public callables with no docstring: {docless_now}")
    assert by_symbol[
        "spacr.qt.bridge.RunRegistry.register"
    ].required_parameters == {"handle"}
    assert by_symbol["spacr.layers.LayerStack.add_image"].docstring, (
        "add_image lost its docstring again; it is no longer the documented "
        "half of this pair")
    event_filter = by_symbol["spacr.qt.app.MainWindow.eventFilter"]
    assert event_filter.required_parameters == {"event", "watched"}
    assert event_filter.required_parameters <= _documented_parameter_names(
        event_filter.docstring)
    assert "docstring above this line" not in event_filter.docstring
    assert by_symbol["spacr.api.MaskConfig"].category == "dataclass_constructor"
    assert by_symbol["spacr.api.MaskConfig"].required_parameters == {"src"}

    # Generated signatures include inherited fields on the concrete class
    # exactly once. ``name`` was the reviewer-found ThresholdGate omission;
    # FigureStyle exercises the cross-module form of the same resolution.
    threshold = by_symbol["spacr.qt.widgets.gate_spec.ThresholdGate"]
    assert threshold.required_parameters == {"name"}
    assert threshold.parameters == {"name", "parent", "column", "low", "high"}
    assert "font_size" in by_symbol[
        "spacr.gene_measurement_compare.ComparisonStyle"
    ].parameters

    panel_unavailable = by_symbol["spacr.regression_qc.PanelUnavailable"]
    assert panel_unavailable.category == "exception_constructor"
    assert panel_unavailable.parameters == {"args"}
    assert panel_unavailable.accepted_documented_parameters == {"args", "reason"}

    round_result = by_symbol["spacr.active_learning.RoundResult"]
    assert not round_result.accepts_arbitrary_keywords
    assert {"round_index", "n_labels", "model_type"} \
        <= round_result.accepted_documented_parameters
    adversarial_round_doc = _PublicCallable(
        symbol=round_result.symbol,
        category=round_result.category,
        parameters=round_result.parameters,
        required_parameters=round_result.required_parameters,
        docstring=round_result.docstring + "\n:param misspelled_field: typo",
        accepted_documented_parameters=(
            round_result.accepted_documented_parameters),
        variant_count=round_result.variant_count,
        docless_variant_count=round_result.docless_variant_count,
        constructor_prose_variant_count=(
            round_result.constructor_prose_variant_count),
    )
    assert _ghost_parameters(adversarial_round_doc) == {"misspelled_field"}

    # Optional-dependency branches are one public runtime-union contract.
    # These definitions used to disappear because the scanner stopped at
    # ``tree.body``; the conditional __all__.append names disappeared too.
    assert by_symbol["spacr.flowview.items.EdgeItem"].parameters == {
        "edge", "source", "target", "source_running",
    }
    for symbol in (
        "spacr.flowview.items.NodeItem",
        "spacr.flowview.items.edge_width",
        "spacr.flowview.panel.FlowGraphicsView",
        "spacr.flowview.panel.FlowViewPanel",
        "spacr.flowview.panel.inspector_text",
        "spacr.qt.widgets.fractal_cascade.render_into",
        "spacr.qt.widgets.fractal_space.render_space_frame",
        "spacr.qt.widgets.fractal_space.sample_space",
    ):
        assert symbol in by_symbol
    for symbol in (
        "spacr.qt.widgets.fractal_cascade.render_into",
        "spacr.qt.widgets.fractal_space.render_space_frame",
        "spacr.qt.widgets.fractal_space.sample_space",
    ):
        # TWO VARIANTS IS THE LOAD-BEARING HALF and still holds: each of
        # these is defined twice, once compiled by Numba and once as a
        # fallback in the `except ImportError` branch, and the inventory has
        # to count VARIANTS rather than symbols or the second definition is
        # invisible to every gate here.
        assert by_symbol[symbol].variant_count == 2
        # WAS 1. The fallback branches were the docless half; 368 documented
        # them, so both variants now carry text. The pairing is what this
        # test is about, not the gap, and the gap closing is the good
        # outcome rather than a reason to move the example.
        assert by_symbol[symbol].docless_variant_count == 0

    # A literal __all__ closes a module; nested functions, properties,
    # private Qt callbacks and non-constructor special methods are not
    # separately callable entries in this project's AutoAPI contract.
    assert "spacr.annotation.annotate_with" not in by_symbol
    assert "spacr.crashreport.collect.environment" not in by_symbol
    assert "spacr.layers.Layer.name" not in by_symbol
    assert "spacr.layers.Colormap.__eq__" not in by_symbol
    assert "spacr.qt.plate_queue.PlateQueue._serialise" not in by_symbol

    # CLI and compatibility contracts remain in the callable denominator but
    # cannot masquerade as rendered/translated AutoAPI. Both installed
    # console targets survive an excluding __all__ / AutoAPI ignore rule.
    setup_source = (
        pathlib.Path(__file__).resolve().parent.parent / "setup.py"
    ).read_text(encoding="utf-8")
    assert "spacr-server=spacr.qt:run_without_setup" in setup_source
    assert "spacr-tutorial=spacr.qt.tutorial.__main__:main" in setup_source
    assert by_symbol["spacr.__main__.main"].exposure == "autoapi"
    assert by_symbol["spacr.qt.run_without_setup"].exposure == "cli_only"
    assert by_symbol[
        "spacr.qt.tutorial.__main__.main"
    ].exposure == "cli_only"
    assert by_symbol[
        "spacr._v1_v2_bridge.v2_channels_from_settings"
    ].exposure == "compatibility"
    assert by_symbol["spacr.qt.run"].exposure == "autoapi"
    assert "spacr.qt.tutorial.engine.render_tutorial" not in by_symbol


def test_no_new_public_callable_lacks_a_docstring():
    """Ratchet every docless executable variant, not merely each symbol."""
    docless = sorted(
        f"{item.symbol}\0{item.docless_variant_count}\0{item.variant_count}"
        for item in _public_callables()
        if item.docless_variant_count
    )
    # 627 -> 526 on 2026-09-04: every public method in
    # `spacr.qt.dnd_handlers` now documents itself. 368's rule is that the
    # improvement is banked in the commit that earns it, or documenting a
    # hundred callables silently buys room to leave a hundred more.
    assert len(docless) == 0
    assert sum(
        item.docless_variant_count for item in _public_callables()
    ) == 0
    assert _sha256_lines(docless) == (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )


def test_no_new_public_callable_ghost_parameters():
    """Ratchet class prose and constructor prose against accepted keywords.

    This is deliberately exact debt rather than a zero-only assertion: a
    deleted ``:param:`` field must change the count and digest just as an
    added typo does. Variadic-keyword constructors are open only when static
    analysis cannot prove a finite conceptual key set.
    """
    ghosts: list[str] = []
    ghost_callables: Counter[str] = Counter()
    ghost_parameters: Counter[str] = Counter()
    for item in _public_callables():
        item_ghosts = _ghost_parameters(item)
        if item_ghosts:
            ghost_callables[item.category] += 1
            ghost_parameters[item.category] += len(item_ghosts)
        ghosts.extend(
            f"{item.symbol}:{name}" for name in item_ghosts)

    # `FormulaPanel:frame` is gone -- it documented a parameter the
    # constructor does not take, and was replaced by the real one.
    assert len(ghosts) == 3
    assert sum(ghost_callables.values()) == 2
    assert ghost_callables == {
        "dataclass_constructor": 2,
    }
    assert ghost_parameters == {
        "dataclass_constructor": 3,
    }
    assert sorted(ghosts) == [
        "spacr.qt.widgets.feature_rank.FeatureScore:is_shape_not_shift",
        "spacr.qt.widgets.gate_spec.GateStats:of_parent",
        "spacr.qt.widgets.gate_spec.GateStats:of_total",
    ]
    assert _sha256_lines(ghosts) == (
        "decf552b966848fdd79950125e74ef9bc944430361f5b9c8b19197dd2658197a"
    )


def test_documented_parameter_parser_matches_rendered_source_styles():
    """Keep accepted Napoleon syntax narrow, source-only and adversarial."""
    accepted = """
    :param native: Native reST field.

    Parameters
    ----------
    left, right : numpy.ndarray
        NumPy permits several names on one field.
    *values
        A NumPy field does not require an explicit type.

    Other Parameters
    ----------------
    optional : bool
        A supported secondary NumPy section.

    Args:
        google (str): Typed Google field.

    Arguments:
        plain: Untyped Google field.

    Parameters:
        napoleon_alias (int): Napoleon's Google-style alias.

    Keyword Args:
        keyword_one: First keyword spelling.

    Keyword Arguments:
        **keyword_rest: Remaining keywords.
    """
    assert _documented_parameter_names(inspect.cleandoc(accepted)) == {
        "native",
        "left",
        "right",
        "values",
        "optional",
        "google",
        "plain",
        "napoleon_alias",
        "keyword_one",
        "keyword_rest",
    }

    rejected = """
    Attributes
    ----------
    numpy_attribute : int
        Object state is not a call parameter.

    :ivar rst_attribute: Also object state, not a call parameter.

    Parameters:
    - markdown_name: This bullet is not an indented Google field.
    """
    assert not _documented_parameter_names(inspect.cleandoc(rejected))


def test_generated_constructor_ivars_cannot_leak_to_ordinary_callables():
    """Accept exact generated-field prose without weakening other contracts."""
    generated = _PublicCallable(
        symbol="spacr.synthetic.Generated",
        category="dataclass_constructor",
        parameters=frozenset({"field", "missing", "optional"}),
        required_parameters=frozenset({"field", "missing"}),
        docstring=inspect.cleandoc("""
            :ivar field: Visible generated-field prose.
            :ivar optional: Optional state is not required debt.
        """),
        accepted_documented_parameters=frozenset({
            "field", "missing", "optional",
        }),
        variant_count=1,
        docless_variant_count=0,
        constructor_prose_variant_count=0,
    )
    assert _generated_constructor_ivar_names(generated) == {"field"}
    assert _missing_required_parameters(generated) == {"missing"}
    assert _missing_required_parameters(
        replace(generated, category="namedtuple_constructor")
    ) == {"missing"}

    for category in (
        "function",
        "method",
        "constructor",
        "exception_constructor",
        "inherited_or_default_constructor",
    ):
        ordinary = replace(generated, category=category)
        assert not _generated_constructor_ivar_names(ordinary)
        assert _missing_required_parameters(ordinary) == {"field", "missing"}

    malformed = replace(generated, docstring=":ivar field\nNo field colon.")
    assert not _generated_constructor_ivar_names(malformed)
    assert _missing_required_parameters(malformed) == {"field", "missing"}


def test_callable_boundary_is_cross_checked_with_i18n_extractor():
    """Require the extractor's keys and content to equal rendered source."""
    from tests.test_graphstyle_api_contract import _current_graphstyle_api, _retired_graphstyle_api

    before_modules = set(sys.modules)
    docs = _documentation_public_docstrings()
    from tests.test_documentation_i18n import _navigator_input_identity_arrival
    _navigator_input_identity_arrival(docs)
    from tests.test_documentation_i18n import (
        _retired_0ab2_measure_api, _retired_732_remote_api, _retired_801_mask_worker_api)
    historical_docs = (docs | _retired_732_remote_api(docs) | _retired_801_mask_worker_api(docs)
                       | _retired_0ab2_measure_api(docs) | _retired_graphstyle_api(docs))
    imported_package_modules = {
        name for name in set(sys.modules) - before_modules
        if name == "spacr" or name.startswith("spacr.")
    }
    assert not imported_package_modules

    actual_callables = _validated_733_easy_mode_callables(list(_public_callables()))
    radius_symbols = {
        "spacr.qt.widgets.ambient.AmbientWidget.gravity_radius",
        "spacr.qt.widgets.ambient.AmbientWidget.set_gravity_radius",
    }
    radius_docs = {item.symbol: item.docstring for item in actual_callables
                   if item.symbol in radius_symbols}
    assert radius_docs.keys() == radius_symbols
    assert {symbol: docs[symbol] for symbol in radius_symbols} == radius_docs
    rendered_documented_callables = {
        item.symbol: item.docstring
        for item in _validated_prior_scn_callables(
            _validated_prior_radius_callables(
                _validated_prior_worker_callables(actual_callables)))
        if item.exposure == "autoapi" and item.docstring
    }
    help_escape_arrivals = {
        "spacr.qt.help_search.HelpSearchField.event":
            "Keep Escape in this field before window shortcuts handle it.\n\n"
            ":param event: the incoming Qt event.\n"
            ":returns: Whether the event was handled.",
    }
    assert {key: docs[key] for key in help_escape_arrivals} == help_escape_arrivals
    assert {key: rendered_documented_callables[key]
            for key in help_escape_arrivals} == help_escape_arrivals
    # The gap between the two is the entries AutoAPI never renders: the
    # configured ignore paths plus the CLI/compatibility entries.
    # 9,427 -> 9,441. Seven public symbols were added earlier today and
    # seven drop-handler methods stopped being aliases, so they now carry
    # their own entry instead of borrowing one.
    # 10,152 -> 10,172 -> 10,213 (2026-09-05): private methods on public
    # classes that gained a docstring get an entry of their own.
    # 10,213 -> 10,230 -> 10,241 (2026-09-07). FROZEN here by agreement:
    # the other session stopped adding public symbols so the localization
    # catalogs could be regenerated against a stable surface.
    # 10,241 -> 10,242 (2026-09-08): the freeze is over and the catalogs
    # were regenerated against it. The one entry is
    # RegexEditorDialog.resizeEvent. The extractor's own ratchet moved
    # 10,237 -> 10,242 over the same span and decomposes the difference:
    # +12 admitted, -7 retired with spacr.seg_metrics gone.
    # 10,243 -> 10,237 with the same six retirements.
    # 10,237 -> 10,306 on 2026-09-10, +69/-6, MEASURED against the catalog
    # of the commit that last set this number rather than reconstructed:
    #     12  spacr.ops_layout      the round well's geometry
    #     11  spacr.ops_stitch      the driver and StitchedWell
    #     10  spacr.ops_phenotype   Phase A4
    #      8  spacr.ops_register    Registration and phase correlation
    #      5  spacr.ops_accel       the three array primitives
    #      4  spacr.ops_cycles      cycle registration without a nuclear stain
    #      2  spacr.ops_solve       the placement solve
    #     17  spacr.qt              layout_policy (5), TourPilot (5),
    #                               two qt.app helpers, the language scope,
    #                               and the rest of two sessions' Qt work
    #     -6  the space accessors, already accounted for above
    # THIS FILE'S RATCHETS WERE SIX DAYS BEHIND, which is the thing worth
    # noticing rather than the number: instruction 372's whole OPS surface
    # had landed and none of these four assertions had been re-recorded, so
    # every one of them failed at once the first time the full non-Qt sweep
    # ran to the end. A ratchet nobody runs is a ratchet nobody updates.
    # 10,306 -> 10,299, -12/+5. 2026-09-10, SECOND MOVE THAT DAY: four symbols added the night
    # before came OFF the public surface. `open_at_the_measured_width`
    # and `the_missing_pip_escape` have one caller each inside
    # `qt/app.py`, `TourPilot` is instantiated once inside
    # `fractal_travel`, and `layout_policy` is read by nothing but
    # `app.py` -- none of the four was API, and twelve entries were
    # about to be translated into nine languages for helpers nobody
    # outside the package calls.
    # A MODULE KEEPS ITS DOCSTRING ON THE INVENTORY whatever it is
    # called, so `_layout_policy` and its four functions come back under
    # the new name; only the underscore on a FUNCTION or CLASS removes
    # one. That is why twelve leave and five return.
    # 10,294 -> 10,339 on 2026-09-11, +45/-0, the merge from main plus one
    # night's Qt work. THE PIN WAS 144 COMMITS BEHIND, which is the same
    # observation this file already records once: "THIS FILE'S RATCHETS WERE
    # SIX DAYS BEHIND ... A ratchet nobody runs is a ratchet nobody updates."
    # It failed on main as well as here, so the merge revealed it rather than
    # caused it. Every one of the 45, by the item that asked for it:
    #
    #     9  spacr.embeddings          386, the embedding engine
    #     9  spacr.ops_compose         372, the composed OPS window
    #     7  spacr.bystanders          388, the infected cell's neighbours
    #     7  spacr.qt.widgets.dose_response
    #                                  387, selectivity index and the Bliss
    #                                  and Loewe surfaces
    #     5  spacr.point_patterns      388, Ripley's K and L
    #     3  spacr.model_zoo           370, the scorecard on a model row
    #     2  spacr.scorecard           370, reading one back
    #     2  spacr.qt.theme            380, the per-window stylesheet:
    #                                  apply_stylesheet_per_window and
    #                                  window_stylesheet
    #     1  spacr.infection           377, uninfected_cells_were_measured
    #
    # A MODULE COUNTS AS ONE ENTRY ON TOP OF ITS SYMBOLS -- bystanders,
    # embeddings, ops_compose and point_patterns are new files, so each
    # brings its own module docstring as well.
    #
    # 10,339 -> 10,394 on 2026-09-11, the same +55 that
    # `test_api_i18n_extractor` decomposes by module -- this test and that
    # one read the same inventory from opposite sides, which is the whole
    # point of the cross-check, so they move together or one of them is
    # wrong.
    #
    # 10,394 -> 10,395 with 380's `set_a_sheeted_widgets_own_rule`, merged
    # after that measurement. Re-measured here rather than carried across:
    # this assertion and the extractor's move together by construction.
    # 10,397 -> 10,398 with 377's `border_rules_agree`, and the extractor's
    # own pin moved in the same change, which is what this cross-check is
    # for: the two are measured by different code and agreeing is the
    # evidence. One moving alone would mean the two disagree about what the
    # public surface is.
    # 10,401 -> 10,478 on 2026-09-13, +77 for Map Barcodes (c753b7de7). The extractor's
    # own pin moved in the same change and by the same amount, which is what
    # this cross-check is for: the two are measured by different code and
    # agreeing is the evidence. One moving alone would mean the two disagree
    # about what the public surface is.
    # 2026-09-14: 10,478 -> 10,531, +53 / -0 by set difference. THIS IS ONE
    # OF FOUR FILES CARRYING THIS NUMBER -- the others are
    # test_api_i18n_extractor (twice), test_api_i18n_frontend and
    # test_documentation_i18n. Moving one and not the rest is how a full
    # sweep found three of them a day late; grep for the literal before
    # believing a single edit was enough.
    # 2026-09-15: 10,533 -> 10,534, +1 / -0 by set difference:
    # `spacr.graph_types.mark_to_start_on`. Dropping that key returns 10,533.
    # All four files moved in the same commit, and the extractor's own pin
    # moved by the same one, which is what this cross-check is for.
    # 10,534 -> 10,541 on 2026-09-15: the seven 372 arrivals named in
    # test_api_i18n_extractor, +7/-0 by set difference against 3f27b926a.
    # 10,541 -> 10,521 on 2026-09-15: the twenty symbols the old OPS engine's
    # deletion removed, named in test_api_i18n_extractor, +0/-20.
    # 2026-09-15: 10,521 -> 10,523, +2 / -0 by set difference:
    # `spacr.barcode_search.SearchThresholds` and its `__post_init__`, the
    # validator that refuses thresholds unable to decide anything. The
    # extractor's own pins moved by the same two in the same commit, and so
    # did test_api_i18n_frontend and test_documentation_i18n.
    # 10,523 -> 10,539 on 2026-09-15: 412's and 416's sixteen public
    # symbols; subtracted, 10,523.
    # 10,539 -> 10,947 on 2026-09-20; see the note at the callable
    # inventory above. The extractor's own pin moved to 10,931 earlier
    # the same day and object_classifier's public functions landed
    # between the two measurements, which is the difference.
    # 10,947 -> 11,166 on 2026-09-21, +219 / -0 by set difference against
    # 6ae5e1b36: the 192 callables named at the callable inventory above
    # plus the module and class docstrings that came with them. The
    # extractor's own pin moved by the same count in the same commit.
    # +7 Timeflows nested helpers; source-bound catalogs exist in all locales.
    # +9 held-out validation entries with nine source-bound locale catalogs.
    # +12 inference/cursor/help/schema entries; matches the source extractor.
    # 11,528 -> 11,651 on 2026-09-25, +124 / -1 by set difference against
    # af6d77376: the 109 callables at the inventory above, 4 new module
    # docstrings and 11 documented constants/attributes, less
    # plaque_preview.render_cellprob. The extractor's pins moved with it.
    # 11,651 -> 11,661 after the rebase: the same ten new callables.
    # 11,661 -> 11,710: the 47 callables above plus mask_engine's
    # FILTER_BOUNDS and FILTER_KEYS.
    # 11,710 -> 11,746 on 2026-09-25: item 523's community-contribution
    # callables, classes and constants, measured after merging nightly
    # b315c0342, whose 503/507/525/526 additions were unpinned there.
    # 11,746 -> 11,758 on 2026-09-25: item 528's eleven callables (named at
    # the callable inventory) and the ContributeMasksDialog class.
    # 11,758 -> 11,816 on 2026-09-26, +60 / -2 by set difference against
    # 4f6c58418 on nightly 88a0ee002: the 59 final_pass_callables below and
    # live_preview.BOUND_ROWS, less prerun's diameter_panel and
    # install_diameter_panel.
    # 11,816 -> 11,834 on 2026-09-26: item 545's eighteen callables, named
    # at the callable inventory above.
    # 11,834 -> 11,835 with item 588's mask_engine.fill_label_holes.
    # 11,835 -> 11,861 with item 570's 26 (25 callables and
    # ControlChartScreen.hit_result), named at the callable inventory.
    # 11,861 -> 11,865 with items 544 and 573: spacr.run_journal's start_blinding, unblind, lock_analysis and check_analysis_lock.
    # 11,865 -> 11,929 on 2026-09-28, +64 / -0, item 593: its 58 callables
    # (named at the callable inventory) plus the modules, classes and
    # constants of folder_consolidation, channel_sorting and
    # qt.widgets.channel_sort_dialog.
    # 11,929 -> 11,942 on 2026-09-29, +13 / -0, item 600: its 11 callables
    # plus the modules spacr.drop_classification and
    # spacr.qt.widgets.organize_for_measure.
    # 2026-10-01: merging, uncertainty and condition-annotation APIs plus
    # shared UI contracts; English manifest regenerated from current source.
    # Calibration Preview contributes one current module overview.
    # F411: +2 documented nested helpers in tabular and command_palette;
    # all 12,036 existing source entries and public callable pins unchanged.
    # 2026-10-02 item 43: +2/-0, the module overviews of spacr._lineage_trees
    # and spacr._lineage_measurements (the API docstring contract requires
    # one per module); all 12,038 prior symbols unchanged.
    # 2026-10-03 F411: +131/-0, documented nested helpers of 111 more modules
    # (tools/nested_helper_docs.ENABLED_MODULES); all 12,040 prior symbols unchanged.
    # 2026-10-03 F411: +46/-0, documented nested helpers of 23 more modules
    # (tools/nested_helper_docs.ENABLED_MODULES); all 12,171 prior symbols unchanged.
    # 2026-10-03 F411: +136/-1 (the -1 is ConditionSourceTable.setModel, removed by nightly), documented nested helpers of 39 more modules
    # (tools/nested_helper_docs.ENABLED_MODULES); all 12,217 prior symbols unchanged.
    # 2026-10-03 F411: +99/-0, documented nested helpers of 19 more modules
    # (tools/nested_helper_docs.ENABLED_MODULES); all 12,352 prior symbols unchanged.
    # 2026-10-03 F411: +95/-0, documented nested helpers of 13 more modules
    # (tools/nested_helper_docs.ENABLED_MODULES); all 12,451 prior symbols unchanged.
    # 2026-10-03 F411: +154/-0, documented nested helpers of 11 more modules
    # (tools/nested_helper_docs.ENABLED_MODULES); all 12,546 prior symbols unchanged.
    # 2026-10-03 F411: +28/-0, documented nested helpers of 1 more module
    # (tools/nested_helper_docs.ENABLED_MODULES); all 12,700 prior symbols unchanged.
    # 2026-10-03 F411: +159/-0, documented nested helpers of 11 more modules
    # (tools/nested_helper_docs.ENABLED_MODULES); all 12,728 prior symbols unchanged.
    # 2026-10-03 F411: +103/-0, documented nested helpers of 3 more modules
    # (tools/nested_helper_docs.ENABLED_MODULES); all 12,887 prior symbols unchanged.
    # 2026-10-03 F411: +81/-0, documented nested helpers of 2 more modules
    # (tools/nested_helper_docs.ENABLED_MODULES); all 12,990 prior symbols unchanged.
    # 2026-10-03 F411: +104/-0, documented nested helpers of 2 more modules
    # (tools/nested_helper_docs.ENABLED_MODULES); all 13,071 prior symbols unchanged.
    # 2026-10-04 item 566: +1/-0, the documented nested helper of
    # spacr.measure._pin_cupy_cudart_headers; all 13,175 prior symbols unchanged.
    # 2026-10-05: cpu_modes.puncta is the sole rendered arrival (item 661).
    # Item 662: +4 public mask_engine YOLO helpers, no removals.
    # All 13,177 prior English records preserved; 662_yolo_support receipt.
    assert docs[
        "spacr.qt.screens.embeddings.EmbeddingsScreen."
        "_subcell_channels_dialog.accept_mapping"
    ] == "Store only a complete four-index choice, then close."
    # 2026-10-06 560: +1/-0, EmbeddingsScreen._subcell_channels_dialog.accept_mapping.
    additions_path = (
        pathlib.Path(__file__).resolve().parent / "data" / "release_contracts"
        / "663_565_560_private_api_arrivals_2026-10-06.json"
    )
    import json

    private_additions = json.loads(additions_path.read_text(encoding="utf-8"))
    assert len(private_additions) == 11
    recolored = (
        "spacr.qt.preferences.PreferencesDialog._build_the_dialog."
        "_sync_custom_colors")
    assert private_additions[recolored] == (
        "Offer custom colours for the seven procedural data-art scenes.")
    assert docs[recolored] == (
        "Offer custom colours for the retained procedural data-art scenes.")
    # 2026-10-18: item 560's Cell-DINO checkpoint picker rewrote two of these
    # arrivals; the contract keeps the 2026-10-06 wording and the current
    # text is pinned here.
    revised_560 = {
        "spacr.embeddings._cell_dino_model.forward": (
            "Return the official DINOv2 head output for each declared crop.\n\n"
            "Channel-Adaptive DINO encodes each plane on its own and returns the\n"
            "class tokens of every plane side by side, as its official\n"
            "bag-of-channels evaluation does."),
        "spacr.qt.screens.embeddings.EmbeddingsScreen._cell_dino_dialog.sync_width": (
            "Show the planes the chosen factory takes; none when adaptive."),
    }
    assert private_additions[
        "spacr.embeddings._cell_dino_model.forward"] == (
        "Return the official DINOv2 head output for each declared crop.")
    assert private_additions[
        "spacr.qt.screens.embeddings.EmbeddingsScreen._cell_dino_dialog.sync_width"] == (
        "The fifth plane belongs only to the Cell Painting factory.")
    assert {key: docs[key] for key in revised_560} == revised_560
    unchanged = private_additions.keys() - {recolored} - revised_560.keys()
    assert {key: docs[key] for key in unchanged} == {
        key: private_additions[key] for key in unchanged}
    assert not private_additions.keys() & rendered_documented_callables.keys()
    channel_additions = json.loads(additions_path.with_name(
        "548_native_channel_private_api_arrival_2026-10-06.json").read_text(encoding="utf-8"))
    assert channel_additions == {
        "spacr.io._preprocess_mapped_volume_series.load_channel":
        "Read one private channel from verified staged stacks."}
    assert {key: docs[key] for key in channel_additions} == channel_additions
    assert not channel_additions.keys() & rendered_documented_callables.keys()
    assert not channel_additions.keys() & private_additions.keys()
    scn_additions = json.loads(additions_path.with_name(
        "424_scn_public_api_arrivals_2026-10-06.json").read_text(encoding="utf-8"))
    assert scn_additions.keys() == {
        "spacr.convert.read_scn", "spacr.convert.scn_to_rgb8",
        "spacr.qt.mask_engine.read_image"}
    from tests.test_documentation_i18n import _current_735_scn_api
    scn_additions = _current_735_scn_api(scn_additions, docs)
    assert {key: docs[key] for key in scn_additions} == scn_additions
    actual_by_symbol = {item.symbol: item for item in actual_callables}
    assert {key: actual_by_symbol[key].docstring for key in scn_additions} == scn_additions
    popup_additions = json.loads(additions_path.with_name(
        "615_popup_api_arrivals_2026-10-07.json").read_text(encoding="utf-8"))
    assert len(popup_additions) == 15
    assert {key: docs[key] for key in popup_additions} == popup_additions
    assert not popup_additions.keys() & (
        private_additions.keys() | radius_symbols | channel_additions.keys()
        | scn_additions.keys())
    background_additions = {
        "spacr.qt.preferences.PreferencesDialog._build_the_dialog."
        "_pick_ambient_background":
        "Keep the candidate fill local until the dialog is saved."}
    assert {key: docs[key] for key in background_additions} == background_additions
    assert not background_additions.keys() & actual_by_symbol.keys()
    assert not background_additions.keys() & (
        private_additions.keys() | radius_symbols | channel_additions.keys()
        | scn_additions.keys() | popup_additions.keys())
    worker_additions = json.loads((
        pathlib.Path(__file__).resolve().parent
        / "data/release_contracts/664_665_worker_api_arrivals_2026-10-08.json"
    ).read_text(encoding="utf-8"))
    assert len(worker_additions) == 8
    assert {key: historical_docs[key] for key in worker_additions} == worker_additions
    assert not worker_additions.keys() & (
        private_additions.keys() | radius_symbols | channel_additions.keys()
        | scn_additions.keys() | popup_additions.keys() | background_additions.keys())
    home_ui_arrivals = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "615_home_ui_api_arrivals_2026-10-08.json").read_text(encoding="utf-8"))
    # 9 -> 10 (2026-10-08, 39bfe8e19): LiveSettingsDialog.close is reviewed
    # in this contract too, as the extractor and documentation tests read it.
    assert len(home_ui_arrivals) == 10
    assert {key: docs[key] for key in home_ui_arrivals} == home_ui_arrivals
    assert not home_ui_arrivals.keys() & worker_additions.keys()
    hidden_close = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "43_hidden_live_preview_close_API_arrival_2026-10-08.json").read_text(encoding="utf-8"))["API_arrivals"]
    assert set(hidden_close) == {"spacr.qt.widgets.live_preview.LiveSettingsDialog.close"}
    assert {key: docs[key] for key in hidden_close} == hidden_close
    assert hidden_close.keys() <= home_ui_arrivals.keys()
    assert not hidden_close.keys() & worker_additions.keys()
    animation_arrivals = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "684_animation_window_api_arrivals_2026-10-10.json").read_text(encoding="utf-8"))
    # Item 684: MainWindow.snap_window, AmbientWidget.set_click_ripples and
    # the Preferences density-follows-theme helper.
    assert len(animation_arrivals) == 3
    assert {key: docs[key] for key in animation_arrivals} == animation_arrivals
    volume_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "672_673_editable_volume_api_arrivals_2026-10-10.json").read_text(encoding="utf-8"))
    assert len(volume_additions) == 32
    from tests.test_documentation_i18n import _current_735_volume_api
    volume_additions = _current_735_volume_api(volume_additions, docs)
    assert {key: docs[key] for key in volume_additions} == volume_additions
    assert not volume_additions.keys() & (
        home_ui_arrivals.keys() | worker_additions.keys()
        | private_additions.keys() | popup_additions.keys())
    # 2026-10-11 item 685: the four model-zoo helpers of 9d48eefa6.
    zoo_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "685_model_zoo_api_arrivals_2026-10-11.json").read_text(encoding="utf-8"))
    assert len(zoo_additions) == 4
    assert {key: docs[key] for key in zoo_additions} == zoo_additions
    # 2026-10-11 item 690: the TEM readers, presets and test-data loaders.
    tem_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "690_tem_api_arrivals_2026-10-11.json").read_text(encoding="utf-8"))
    assert len(tem_additions) == 10
    assert {key: docs[key] for key in tem_additions} == tem_additions
    # F534 (2026-10-11): run_spatial_masks / run_spatial_map, their settings
    # helpers, the PageFold surface and the two Spatial switches.
    spatial_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "534_spatial_api_arrivals_2026-10-11.json").read_text(encoding="utf-8"))
    assert len(spatial_additions) == 22
    assert {key: docs[key] for key in spatial_additions} == spatial_additions
    assert not spatial_additions.keys() & (
        zoo_additions.keys() | tem_additions.keys() | volume_additions.keys())
    zoo_additions = {**zoo_additions, **tem_additions, **spatial_additions}
    # N691 (2026-10-11): MitoNet's weights, post-processing, runner and the
    # Third-party test in spacr.model_zoo.
    mitonet_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "691_mitonet_api_arrivals_2026-10-11.json").read_text(encoding="utf-8"))
    assert len(mitonet_additions) == 4
    from tests.test_documentation_i18n import _current_718_mitonet_api
    mitonet_additions = _current_718_mitonet_api(mitonet_additions, docs)
    assert {key: docs[key] for key in mitonet_additions} == mitonet_additions
    assert not mitonet_additions.keys() & zoo_additions.keys()
    zoo_additions = {**zoo_additions, **mitonet_additions}
    drawing_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "692_three_d_mask_drawing_api_arrivals_2026-10-11.json").read_text(encoding="utf-8"))
    assert len(drawing_additions) == 8
    assert {key: docs[key] for key in drawing_additions} == drawing_additions
    assert not drawing_additions.keys() & (zoo_additions.keys() | volume_additions.keys())
    zoo_additions = {**zoo_additions, **drawing_additions}
    apply_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "prefs_apply_api_arrivals_2026-10-12.json").read_text(encoding="utf-8"))
    assert len(apply_additions) == 8
    assert {key: docs[key] for key in apply_additions} == apply_additions
    assert not apply_additions.keys() & zoo_additions.keys()
    zoo_additions = {**zoo_additions, **apply_additions}
    a11y_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "655_accessibility_api_arrivals_2026-10-12.json").read_text(encoding="utf-8"))
    assert len(a11y_additions) == 15
    assert {key: docs[key] for key in a11y_additions} == a11y_additions
    assert not a11y_additions.keys() & zoo_additions.keys()
    zoo_additions = {**zoo_additions, **a11y_additions}
    in_container_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts" / "673_volume_in_container_api_arrivals_2026-10-12.json").read_text(encoding="utf-8"))
    assert len(in_container_additions) == 2
    assert {key: docs[key] for key in in_container_additions} == in_container_additions
    assert not in_container_additions.keys() & zoo_additions.keys()
    zoo_additions = {**zoo_additions, **in_container_additions}
    export_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts" / "693_export_settings_api_arrivals_2026-10-12.json").read_text(encoding="utf-8"))
    assert len(export_additions) == 3
    assert {key: docs[key] for key in export_additions} == export_additions
    assert not export_additions.keys() & zoo_additions.keys()
    zoo_additions = {**zoo_additions, **export_additions}
    response_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts" / "144_regression_response_api_arrivals_2026-10-12.json").read_text(encoding="utf-8"))
    assert len(response_additions) == 3
    assert {key: docs[key] for key in response_additions} == response_additions
    assert not response_additions.keys() & zoo_additions.keys()
    zoo_additions = {**zoo_additions, **response_additions}
    splash_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts" / "694_startup_splash_api_arrivals_2026-10-12.json").read_text(encoding="utf-8"))
    assert len(splash_additions) == 21
    from tests.test_documentation_i18n import _current_startup_frame_stats_api
    splash_additions = _current_startup_frame_stats_api(splash_additions, docs)
    assert {key: docs[key] for key in splash_additions} == splash_additions
    assert not splash_additions.keys() & zoo_additions.keys()
    zoo_additions = {**zoo_additions, **splash_additions}
    sequence_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts" / "695_startup_sequence_api_arrivals_2026-10-12.json").read_text(encoding="utf-8"))
    assert len(sequence_additions) == 5
    from tests.test_documentation_i18n import _current_startup_sequence_api
    sequence_additions = _current_startup_sequence_api(sequence_additions, docs)
    assert {key: docs[key] for key in sequence_additions} == sequence_additions
    assert not sequence_additions.keys() & zoo_additions.keys()
    zoo_additions = {**zoo_additions, **sequence_additions}
    tutorial_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "tutorial_cli_api_changes_2026-10-12.json").read_text(encoding="utf-8"))["added"]
    assert len(tutorial_additions) == 3
    assert {key: docs[key] for key in tutorial_additions} == tutorial_additions
    assert not tutorial_additions.keys() & zoo_additions.keys()
    zoo_additions = {**zoo_additions, **tutorial_additions}
    # 2026-10-12: the model card viewer (WS) adds spacr.model_cards and spacr.qt.widgets.model_card_viewer; one named contract.
    model_card_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts" / "model_cards_api_arrivals_2026-10-12.json").read_text(encoding="utf-8"))
    assert len(model_card_additions) == 27
    assert {key: docs[key] for key in model_card_additions} == model_card_additions
    assert not model_card_additions.keys() & zoo_additions.keys()
    zoo_additions = {**zoo_additions, **model_card_additions}
    # 2026-10-13: Mask Live filter debounce adds three methods and one constant; one named contract.
    debounce_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts" / "mask_live_filter_debounce_api_arrivals_2026-10-13.json").read_text(encoding="utf-8"))
    assert len(debounce_additions) == 4
    assert {key: docs[key] for key in debounce_additions} == debounce_additions
    assert not debounce_additions.keys() & zoo_additions.keys()
    zoo_additions = {**zoo_additions, **debounce_additions}
    # 2026-10-13: ConsolePanel.warm_notice_glyphs (71a7563af) lays out the notice glyphs ahead of a first Run; one named contract.
    warm_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts" / "console_warm_notice_glyphs_api_arrival_2026-10-13.json").read_text(encoding="utf-8"))
    assert len(warm_additions) == 1
    assert {key: docs[key] for key in warm_additions} == warm_additions
    assert not warm_additions.keys() & zoo_additions.keys()
    zoo_additions = {**zoo_additions, **warm_additions}
    # 2026-10-13: Quitting with work in flight (retire_live_work) and the Preferences warm-up polish (_PreferencesWindow.event); one named contract.
    quit_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts" / "quit_and_warmup_api_arrivals_2026-10-13.json").read_text(encoding="utf-8"))
    assert len(quit_additions) == 3
    assert {key: docs[key] for key in quit_additions} == quit_additions
    assert not quit_additions.keys() & zoo_additions.keys()
    zoo_additions = {**zoo_additions, **quit_additions}
    # 2026-10-14: Item 700 client: anonymised error reports through spaCR's relay, the first-run notice and the hosted AI provider; one named contract.
    client700_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "700_anonymous_reports_client_api_arrivals_2026-10-14.json").read_text(encoding="utf-8"))
    assert len(client700_additions) == 55
    from tests.test_documentation_i18n import _current_700_client_api
    client700_additions = _current_700_client_api(client700_additions, docs)
    assert {key: docs[key] for key in client700_additions} == client700_additions
    assert not client700_additions.keys() & zoo_additions.keys()
    zoo_additions = {**zoo_additions, **client700_additions}
    # 2026-10-15: Item 700: spaCR AI summary scrubbing, saved explanations and question cache keys; one named contract.
    s700_additions = json.loads((pathlib.Path(__file__).resolve().parent / "data/release_contracts"
        / "700_ai_summary_and_saved_answers_api_arrivals_2026-10-15.json").read_text(encoding="utf-8"))
    assert len(s700_additions) == 20
    assert {key: docs[key] for key in s700_additions} == s700_additions
    assert not s700_additions.keys() & zoo_additions.keys()
    zoo_additions = {**zoo_additions, **s700_additions}
    # 2026-10-15: Item 673: napari-like True 3D view (3-D volume rendering in spacr.layers and its ray helper); one named contract.
    n673_additions = json.loads((pathlib.Path(__file__).resolve().parent / "data/release_contracts"
        / "673_napari_true3d_api_arrivals_2026-10-15.json").read_text(encoding="utf-8"))
    assert len(n673_additions) == 8
    assert {key: docs[key] for key in n673_additions} == n673_additions
    assert not n673_additions.keys() & zoo_additions.keys()
    zoo_additions = {**zoo_additions, **n673_additions}
    # 2026-10-16: Item 673 speed follow-up: GPU volume renderer, render scale, surface finishes, magnifier cube and True 3D render settings; one named contract.
    n673g_additions = json.loads((pathlib.Path(__file__).resolve().parent / "data/release_contracts"
        / "673_true3d_gpu_api_arrivals_2026-10-16.json").read_text(encoding="utf-8"))
    assert len(n673g_additions) == 23
    assert {key: docs[key] for key in n673g_additions} == n673g_additions
    assert not n673g_additions.keys() & zoo_additions.keys()
    zoo_additions = {**zoo_additions, **n673g_additions}
    # 2026-10-16: Item 673 wgpu follow-up: Vulkan/Metal/Direct3D 12 renderer, adapter listing, GPU-off switch, backend chain, doctor row and the without-wgpu update override; one named contract.
    n673w_additions = json.loads((pathlib.Path(__file__).resolve().parent / "data/release_contracts"
        / "673_wgpu_api_arrivals_2026-10-16.json").read_text(encoding="utf-8"))
    assert len(n673w_additions) == 20
    assert {key: docs[key] for key in n673w_additions} == n673w_additions
    assert not n673w_additions.keys() & zoo_additions.keys()
    zoo_additions = {**zoo_additions, **n673w_additions}
    for contract, expected_count in (
        ("560_embedding_demo_api_arrivals_2026-10-16.json", 2),
        ("705_volume_measure_api_arrivals_2026-10-16.json", 10),
        ("706_object_detection_3d_api_arrivals_2026-10-17.json", 2),
        ("560_dinov2_drop_in_api_arrivals_2026-10-17.json", 3),
        ("560_cell_dino_checkpoints_api_arrivals_2026-10-18.json", 1),
        ("703_background_update_and_uninstall_api_arrivals_2026-10-17.json", 17),
        ("708_label_time_api_arrivals_2026-10-16.json", 13),
        ("561_classifier_api_arrivals_2026-10-15.json", 19),
        ("180_session_figure_api_arrivals_2026-10-15.json", 2),
        ("712_timelapse_test_data_api_arrivals_2026-10-18.json", 4),
        ("thumbnail_popup_close_api_arrival_2026-10-21.json", 1),
        ("current_embedding_mil_api_arrivals_2026-10-23.json", 2),
        ("538_718_calibrated_preview_and_metal_api_arrivals_2026-10-23.json", 8),
        ("707_home_masthead_fit_api_arrival_2026-10-24.json", 1),
        ("718_metal_reducer_method_api_arrivals_2026-10-24.json", 8),
        ("718_metal_loader_iterator_api_arrival_2026-10-24.json", 1),
        ("538_signed_cell_measurement_api_arrival_2026-10-24.json", 1),
        ("707_api_help_label_size_hint_api_arrival_2026-10-24.json", 1),
        ("707_background_imports_and_overview_defaults_api_arrivals_2026-10-25.json", 5),
        ("733_easy_mode_api_arrivals_2026_10_26.json", 4),
        ("733_navigator_ai_provider_api_arrival_2026-10-28.json", 1),
        ("441_indexed_scanr_import_api_arrivals_2026-10-28.json", 2),
        ("733_navigator_input_identity_api_arrival_2026-10-29.json", 1),
        ("ops_phenotype_path_api_arrivals_2026-11-05.json", 14),
        ("recruitment_confounders_api_arrivals_2026-11-05.json", 6),
        ("assay_panels_api_arrivals_2026-11-06.json", 21),
        ("assay_report_api_arrivals_2026-11-06.json", 69),
        ("crop_window_gpu_governor_api_arrivals_2026-11-06.json", 12),
        ("embed_store_api_arrivals_2026-11-06.json", 3),
        ("moa_profiles_api_arrivals_2026-11-06.json", 2),
        ("per_cell_export_api_arrivals_2026-11-07.json", 2),
        ("integrate_1107_api_arrivals_2026-11-07.json", 7),
        ("division_analysis_api_arrivals_2026-11-07.json", 9),
        ("ops_ownership_flatfield_funk_api_arrivals_2026-11-07.json", 18),
        ("854_ops_tvn_api_arrivals_2026-11-07.json", 10),
        ("855_ops_clusters_api_arrivals_2026-11-07.json", 19),
        ("856_ops_mitotic_api_arrivals_2026-11-07.json", 9),
        ("864_867_division_units_bootstrap_api_arrivals_2026-11-08.json", 3),
        ("750_public_datasets_api_arrivals_2026-11-08.json", 11),
        ("751_published_reference_api_arrivals_2026-11-09.json", 8),
        ("865_866_budding_prediction_api_arrivals_2026-11-09.json", 10),
        ("795_moa_benchmark_api_arrivals_2026-11-09.json", 10),
        ("871_911_bmc_paper_items_api_arrivals_2026-11-09.json", 169),
        ("884_911_bmc_paper_items_2_api_arrivals_2026-11-10.json", 376),
        ("912_917_bmc_paper_items_3_api_arrivals_2026-11-10.json", 54),
        ("918_923_bmc_paper_items_4_api_arrivals_2026-11-11.json", 112),
        ("annotate_jump_api_arrivals_2026-11-11.json", 4),
        ("issue_186_png_list_annotations_api_arrivals_2026-11-11.json", 3),
        ("gate_editor_png_list_annotations_api_arrivals_2026-11-12.json", 1),
        ("890_917_bmc_paper_remaining_api_arrivals_2026-11-12.json", 5),
        ("measure_profile_families_api_arrivals_2026-11-12.json", 16),
        ("910_899_paper_remaining_api_arrivals_2026-11-12.json", 3),
        ("928_929_ops_consensus_bench_api_arrivals_2026-11-12.json", 22),
        ("930_ops_tile_affine_api_arrivals_2026-11-13.json", 4),
        ("933_illumination_nuclear_flatfield_api_arrivals_2026-11-13.json", 4),
        ("939_ops_decode_threshold_auto_api_arrivals_2026-11-13.json", 2),
        ("937_aggregation_feature_defaults_api_arrivals_2026-11-13.json", 3),
        ("936_940_stitch_core_api_arrivals_2026-11-13.json", 12),
        ("934_measure_ops_features_api_arrivals_2026-11-13.json", 3),
        ("stage3_hybrid_profile_api_arrivals_2026-11-13.json", 2),
        ("938_run_progress_api_arrivals_2026-11-13.json", 20),
        ("941_measure_optional_families_api_arrivals_2026-11-13.json", 1),
        ("945_ops_large_site_mask_vram_api_arrivals_2026-11-14.json", 3),
        ("938_progress_reporters_api_arrivals_2026-11-14.json", 3),
        ("942_ops_autotune_api_arrivals_2026-11-14.json", 3),
        ("949_ops_fdr_calibration_api_arrivals_2026-11-16.json", 3),
        ("955_ops_fdr_sweep_api_arrivals_2026-11-16.json", 1),
        ("957_make_masks_point_mode_api_arrivals_2026-11-15.json", 23),
        ("948_ops_pairs_consensus_api_arrivals_2026-11-15.json", 6),
        ("965_ops_large_site_r2_nuclei_api_arrivals_2026-11-16.json", 1),
        ("969_ops_settings_layout_api_arrivals_2026-11-17.json", 3),
        ("figprefs_pipeline_figures_api_arrivals_2026-11-19.json", 1),
        ("figstyle_spacr_graphs_api_arrivals_2026-11-19.json", 9),
        ("graphstyle_g1_api_arrivals_2026-11-23.json", 22),
        ("973_ops_voyager3_api_arrivals_2026-11-17.json", 9),
        ("cachepos_ops_field_cache_api_arrivals_2026-11-20.json", 1),
        ("971_ops_live_preview_api_arrivals_2026-11-17.json", 2),
        ("960_ops_grid_search_api_arrivals_2026-11-17.json", 2),
        ("968_ops_power_sim_api_arrivals_2026-11-17.json", 11),
        ("974_spacr_store_api_arrivals_2026-11-17.json", 16),
        ("964_ops_feature_screen_api_arrivals_2026-11-17.json", 2),
        ("codex_issues_1119_api_arrivals_2026-11-19.json", 2),
        ("961_ops_insitu_api_arrivals_2026-11-17.json", 1),
        ("987b_mask_batches_api_arrivals_2026-11-20.json", 1),
        ("993_cli_preflight_reporting_api_arrivals_2026-11-20.json", 1),
        ("992_ops_maxproj_api_arrivals_2026-11-20.json", 14),
        ("990_ops_cell_cycle_api_arrivals_2026-11-21.json", 20),
        ("1006_ops_flatfield_channel_fit_api_arrivals_2026-11-21.json", 4),
        ("998_cpg_measure_api_arrivals_2026-11-20.json", 9),
        ("983_ome_zarr_images_and_crops_api_arrivals_2026-11-19.json", 49),
        ("985_ome_zarr_convert_api_arrivals_2026-11-19.json", 2),
        ("x_ops_cellpose_shared_batches_api_arrivals_2026-11-20.json", 4),
        ("w_mask_tracing_api_arrivals_2026-11-20.json", 1),
        ("1002_settings_unknown_keys_api_arrivals_2026-11-20.json", 1),
        ("1007_ome_zarr_ngff06_api_arrivals_2026-11-21.json", 3),
        ("1008a_measure_block_families_api_arrivals_2026-11-21.json", 1),
        ("1007c_ome_zarr_registration_api_arrivals_2026-11-21.json", 2),
        ("1008b_colocalisation_otsu_api_arrivals_2026-11-21.json", 1),
        ("1008c_cytoskeleton_api_arrivals_2026-11-21.json", 1),
        ("1014_never_api_arrivals_2026-11-22.json", 2),
        ("1007b_ome_zarr_upgrade_api_arrivals_2026-11-21.json", 1),
        ("1007b_convert_upgrade_api_arrivals_2026-11-22.json", 1),
        ("1013_neighbour_bleed_api_arrivals_2026-11-22.json", 1),
    ):
        additions = json.loads((pathlib.Path(__file__).resolve().parent
            / "data/release_contracts" / contract).read_text(encoding="utf-8"))
        if contract == "figstyle_spacr_graphs_api_arrivals_2026-11-19.json":
            additions = _current_graphstyle_api(additions)
        from tests.test_ops_fdr_never_1014 import _current_never_api
        additions = _current_never_api(additions)
        from tests.test_ops_neighbour_sources_1013 import _current_neighbour_api
        additions = _current_neighbour_api(additions)
        from tests.test_ops_phfields_sources import _current_phfields_api
        additions = _current_phfields_api(additions)
        from tests.l5_api_hooks import _current_l5_api
        additions = _current_l5_api(additions)
        from tests.phtables_store_api_hooks import _current_phtables_api
        additions = _current_phtables_api(additions)
        from tests.l5_api_hooks import _current_l5_api
        additions = _current_l5_api(additions)
        from tests.genotype_1023_api_hooks import _current_1023_api
        additions = _current_1023_api(additions)
        if contract == "703_background_update_and_uninstall_api_arrivals_2026-10-17.json":
            additions = _posix_update_prepared_key_move(additions, docs)
        if contract == "538_718_calibrated_preview_and_metal_api_arrivals_2026-10-23.json":
            from tests.test_documentation_i18n import _current_718_metal_class_api
            additions = _current_718_metal_class_api(additions, docs)
        if contract == "733_easy_mode_api_arrivals_2026_10_26.json":
            from tests.test_documentation_i18n import _current_733_easy_mode_api
            additions = _current_733_easy_mode_api(additions, docs)
        if contract == "ops_phenotype_path_api_arrivals_2026-11-05.json":
            from tests.test_documentation_i18n import _current_1008a2_ops_api
            additions = _current_1008a2_ops_api(additions, docs)
        if contract == "983_ome_zarr_images_and_crops_api_arrivals_2026-11-19.json":
            from tests.test_documentation_i18n import _current_1007_ome_zarr_api
            additions = _current_1007_ome_zarr_api(additions, docs)
        if contract == "990_ops_cell_cycle_api_arrivals_2026-11-21.json":
            from tests.test_ops_cell_cycle_queue_990 import (
                _current_queue_api, _current_inherited_module_api)

            additions = _current_inherited_module_api(_current_queue_api(additions))
            from tests.test_ops_cell_cycle_followup_990 import _current_followup_api

            additions = _current_followup_api(additions, docs)
        from tests.api_docs_successor_hooks import _current_api_docs_2026_12_25
        additions = _current_api_docs_2026_12_25(additions)
        assert len(additions) == expected_count
        assert {key: docs[key] for key in additions} == additions
        assert not additions.keys() & zoo_additions.keys()
        zoo_additions = {**zoo_additions, **additions}
    from tests.phtables_store_api_hooks import _phtables_store_birth_arrivals
    zoo_additions = {**zoo_additions, **_phtables_store_birth_arrivals(zoo_additions)}
    from tests.store_hardening_s0_api_hooks import _s0_birth_arrivals
    zoo_additions = {**zoo_additions, **_s0_birth_arrivals(zoo_additions)}
    from tests.store_edit_log_s5_api_hooks import _s5_birth_arrivals
    zoo_additions = {**zoo_additions, **_s5_birth_arrivals(zoo_additions)}
    from tests.cropstore_rule43_api_hooks import _current_cropstore_rule43_api
    zoo_additions = {**zoo_additions, **_current_cropstore_rule43_api(zoo_additions)}
    from tests.complex_shap_api_hooks import _current_complex_shap_api
    zoo_additions = {**zoo_additions, **_current_complex_shap_api(zoo_additions)}
    from tests.store_read_side_s6_api_hooks import _s6_birth_arrivals
    zoo_additions = {**zoo_additions, **_s6_birth_arrivals(zoo_additions)}
    from tests.store_read_side_s6_api_hooks import _s6_docs_arrivals
    zoo_additions = {**zoo_additions, **_s6_docs_arrivals(zoo_additions)}
    from tests.l3_api_hooks import _current_l3_api
    zoo_additions = {**zoo_additions, **_current_l3_api(zoo_additions)}
    from tests.l4_api_hooks import _current_l4_api
    zoo_additions = {**zoo_additions, **_current_l4_api(zoo_additions)}
    from tests.merge_1017_api_hooks import _current_1017_api
    zoo_additions = {**zoo_additions, **_current_1017_api(zoo_additions)}
    from tests.genotype_1023_api_hooks import _current_1023_arrivals
    zoo_additions = {**zoo_additions, **_current_1023_arrivals(zoo_additions)}
    from tests.l5_api_hooks import _current_l5_arrivals
    zoo_additions = {**zoo_additions, **_current_l5_arrivals(zoo_additions)}
    # 2026-10-15: Item 370: scorecard state, its sentence and the matched-stock export rows; one named contract.
    s370_additions = json.loads((pathlib.Path(__file__).resolve().parent / "data/release_contracts"
        / "370_scorecard_states_and_export_api_arrivals_2026-10-15.json").read_text(encoding="utf-8"))
    assert len(s370_additions) == 3
    assert {key: docs[key] for key in s370_additions} == s370_additions
    assert not s370_additions.keys() & zoo_additions.keys()
    zoo_additions = {**zoo_additions, **s370_additions}
    # 2026-11-24: item 0aj, OME-Zarr native storage; one named contract.
    from tests.omezarr_native_api_hooks import _omezarr_native_birth_arrivals
    zoo_additions = {**zoo_additions, **_omezarr_native_birth_arrivals(zoo_additions)}
    # 2026-10-14: the nested journal note helper of _transactional_runtime_update gains a docstring; one named contract.
    note_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts" / "install_cleanup_note_api_arrival_2026-10-14.json").read_text(encoding="utf-8"))
    assert len(note_additions) == 1
    assert {key: docs[key] for key in note_additions} == note_additions
    assert not note_additions.keys() & zoo_additions.keys()
    zoo_additions = {**zoo_additions, **note_additions}
    # 2026-10-13: Closing the model zoo picker or backend installer mid-download (BackendInstallDialog.done) and worker emits that survive a deleted receiver; one named contract.
    thread_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts" / "thread_retire_api_arrivals_2026-10-13.json").read_text(encoding="utf-8"))
    assert len(thread_additions) == 3
    assert {key: docs[key] for key in thread_additions} == thread_additions
    assert not thread_additions.keys() & zoo_additions.keys()
    zoo_additions = {**zoo_additions, **thread_additions}
    # 2026-10-12: DnaRainWidget.changeEvent (ff1b3c1f2) claims opaque painting after a restyle; one named contract.
    dna_rain_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts" / "dna_rain_change_event_api_arrival_2026-10-12.json").read_text(encoding="utf-8"))
    assert len(dna_rain_additions) == 1
    assert {key: docs[key] for key in dna_rain_additions} == dna_rain_additions
    assert not dna_rain_additions.keys() & zoo_additions.keys()
    zoo_additions = {**zoo_additions, **dna_rain_additions}
    # 2026-10-12: the ParaScape launcher pins its minimum release and launches the console script; three arrivals.
    launcher_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "parascape_launcher_api_arrivals_2026-10-12.json").read_text(encoding="utf-8"))
    assert len(launcher_additions) == 3
    assert {key: docs[key] for key in launcher_additions} == launcher_additions
    assert not launcher_additions.keys() & zoo_additions.keys()
    zoo_additions = {**zoo_additions, **launcher_additions}
    late_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "reviewed_api_surface_arrivals_2026-10-15.json").read_text(encoding="utf-8"))
    # 2026-10-19: 19, AiToggleLabel.paintEvent retired (native focus layer).
    assert len(late_additions) == 19
    assert {key: docs[key] for key in late_additions} == late_additions
    assert not late_additions.keys() & zoo_additions.keys()
    ssh_additions = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "699_ssh_connection_worker_api_arrival_2026-10-14.json").read_text(encoding="utf-8"))
    assert len(ssh_additions) == 1
    assert {key: historical_docs[key] for key in ssh_additions} == ssh_additions
    assert not ssh_additions.keys() & (zoo_additions.keys() | late_additions.keys())
    zoo_additions = {**zoo_additions, **late_additions, **ssh_additions}
    help_changes = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts" / "411_help_api_changes_2026-10-18.json").read_text(encoding="utf-8"))
    help_arrivals = help_changes["added"]
    assert set(help_arrivals) == {
        "spacr.qt.preferences._count_store_moves.set_path",
        "spacr.qt.screens.settings_model._import_attribution_off_the_gui_thread._work",
        "spacr.qt.screens.regression.HitsOpener.press",
    }
    assert {key: docs[key] for key in help_arrivals} == help_arrivals
    assert not help_arrivals.keys() & zoo_additions.keys()
    publication_key = "spacr.qt.screens.regression.open_publication_figure"
    assert help_changes["changed"] == {publication_key: {
        "before": "Build the Volcano Explorer seeded from ``screen``'s results panel.",
        "after": docs[publication_key],
    }}
    assert docs[publication_key].startswith(
        help_changes["changed"][publication_key]["before"] + "\n\n")
    zoo_additions = {**zoo_additions, **help_arrivals}
    approval_preferences = json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "43_approval_and_cached_preferences_api_arrivals_2026-10-18.json").read_text(encoding="utf-8"))
    assert approval_preferences.pop("spacr.qt.preferences._count_store_writes.write")
    assert "spacr.qt.preferences._count_store_writes.write" not in docs
    assert set(approval_preferences) == {
        "spacr.qt.ai.prompts.tool_approval_note",
        "spacr.qt.ai.providers.ClaudeCliProvider.allow_once",
        "spacr.qt.ai.providers.describe_tool_call",
        "spacr.qt.ai.providers.tool_rule",
        "spacr.qt.preferences._remembered.read",
    }
    assert {key: docs[key] for key in approval_preferences} == approval_preferences
    approval_callables = approval_preferences.keys() & rendered_documented_callables.keys()
    assert approval_callables == {
        "spacr.qt.ai.prompts.tool_approval_note",
        "spacr.qt.ai.providers.ClaudeCliProvider.allow_once",
        "spacr.qt.ai.providers.describe_tool_call",
        "spacr.qt.ai.providers.tool_rule",
    }
    assert {key: rendered_documented_callables[key] for key in approval_callables} == {
        key: approval_preferences[key] for key in approval_callables
    }
    assert not approval_preferences.keys() & (
        hidden_close.keys() | home_ui_arrivals.keys() | worker_additions.keys()
        | private_additions.keys() | radius_symbols | channel_additions.keys()
        | scn_additions.keys() | popup_additions.keys() | background_additions.keys()
        | animation_arrivals.keys() | volume_additions.keys() | zoo_additions.keys()
    )
    zoo_additions = {**zoo_additions, **approval_preferences}
    navigator_helper_arrivals = {
        "spacr.qt.widgets.home._EasyHomePage._choose_navigator_ai.configure":
            "Reuse the existing install and sign-in dialog without sending a task.",
    }
    assert {key: docs[key] for key in navigator_helper_arrivals} == navigator_helper_arrivals
    assert {key: zoo_additions[key] for key in navigator_helper_arrivals} == navigator_helper_arrivals
    current_help_arrivals = help_escape_arrivals
    assert not current_help_arrivals.keys() & (
        hidden_close.keys() | home_ui_arrivals.keys() | worker_additions.keys()
        | private_additions.keys() | radius_symbols | channel_additions.keys()
        | scn_additions.keys() | popup_additions.keys() | background_additions.keys()
        | animation_arrivals.keys() | volume_additions.keys() | zoo_additions.keys()
    )
    zoo_additions = {**zoo_additions, **current_help_arrivals}
    from tests.test_documentation_i18n import _retired_707_home_api
    from tests.store_read_side_s6_api_hooks import _retired_s6_browser_api
    retired_home = _retired_707_home_api(docs)
    # 2026-11-01 items 748/749: 13149 -> 13153 for LabelsLayer.{color,contour},
    # GateEditorPanel.run_cluster_in_background and
    # GateEditorScreen.save_graph_in_background.
    # 2026-11-01 item 749: 13153 -> 13154 for
    # OrganismScreen.refresh_maturity_visibility.
    # 2026-11-03 item 749: 13154 -> 13157 for dock.SectionHeader.set_open, .event and .paintEvent.
    # 2026-11-05 items 791, 770, 771: 13157 -> 13179, +22: the seventeen functions, the
    # spacr.division_analysis module docstring and batch_correction's
    # EMBEDDING_METHODS, TVN_WHITENINGS, TVN_SCOPES and HARMONY_MISSING_MESSAGE.
    # 2026-11-13 items 936/940: 13179 -> 13181, the spacr.stitch_core module
    # docstring and StripRegistration.shift.
    # 2026-11-21 train 7: 13181 -> 13183, the nested OPS helpers
    # _ph_merged.persist and _ph_crops.ordered_results; exact prose below.
    train7_nested_arrivals = {
        "spacr.ops_engine._ph_merged.persist":
            "Commit one worker payload in the parent and retain only its small report.",
    }
    assert {key: docs[key] for key in train7_nested_arrivals} == train7_nested_arrivals
    assert "spacr.ops_engine._ph_crops.ordered_results" not in docs
    from tests.api_docs_successor_hooks import _arrivals_api_docs_2026_12_25
    arrivals_2026_12_25, retired_2026_12_25 = _arrivals_api_docs_2026_12_25(docs)
    zoo_additions = {**zoo_additions, **arrivals_2026_12_25}
    assert len((historical_docs.keys() - hidden_close.keys() - home_ui_arrivals.keys() - worker_additions.keys() - private_additions.keys() - radius_symbols
               - channel_additions.keys() - scn_additions.keys()
               - popup_additions.keys() - background_additions.keys()
               - animation_arrivals.keys()
               - volume_additions.keys()
               - zoo_additions.keys()) | retired_home.keys()
               | _retired_s6_browser_api(docs).keys() | retired_2026_12_25) == 13183
    # 2026-10-31: 13,138 -> 13,149, +11 documented symbols: the eight public
    # callables above plus the nested helpers _CrampedScroll._fit_content.tallest
    # and MakeMasksScreen._hold_the_title_bar_to_its_text.measure and
    # .measure_now.
    # 2026-10-20: 13,139 -> 13,138, item 127: the spacr.regression_search
    # shim module left in 1.5.1.6.
    # 2026-10-19: 13,154 -> 13,153, FoldButton.paintEvent retired (native
    # verdict-dot layer).
    # 2026-10-15 item 700: 13,182 -> 13,154, the 28 first-run setup symbols
    # retired with the AI-assistant and GitHub pages; nothing added.
    # 7,745 -> 7,853: the 101 drop-handler methods and the seven public
    # symbols added earlier today all render their own docstring now.
    # 8,457 -> 8,458 on 2026-09-08 with the same one entry moving every
    # figure in this test: RegexEditorDialog.resizeEvent is both a public
    # callable and a rendered documented one.
    # 8,460 -> 8,454: the six space accessors retired under 364.
    # 8,454 -> 8,503, the same +49: every one of the new callables is
    # rendered, so this tracks the total rather than diverging from it.
    # 8,503 -> 8,493, the same -10 as the callable total above: every
    # withdrawn callable was a rendered one, so this keeps tracking the
    # total rather than diverging from it.
    # 8,493 -> 8,530, the same +37 as the callable total: every new
    # callable is rendered, so this keeps tracking the total rather
    # than diverging from it.
    # 8,530 -> 8,577, the same +47 as the callable total: every new
    # callable is rendered, so this keeps tracking the total rather than
    # diverging from it.
    # 8,579 -> 8,580, the same single arrival: `border_rules_agree` is
    # rendered AND documented, so it lands in both this set and the
    # extractor's, which is what makes the two halves agree.
    # 8,583 -> 8,646, the same +63 as the total: every Map Barcodes callable
    # is both rendered and documented, so this tracks the inventory instead
    # of diverging from it. A divergence here would mean a new callable that
    # the API pages do not render.
    # 8,646 -> 8,691, the same +45 as the exposure counter above.
    # 8,691 -> 8,692 on 2026-09-15, the same +1 as the exposure counter:
    # `mark_to_start_on` is both rendered and documented.
    # 8,692 -> 8,698 on 2026-09-15, the same +6 as the callable total: all
    # six 372 arrivals are rendered and documented.
    # 8,698 -> 8,679 on 2026-09-15, the same -19 as the callable total.
    # 8,679 -> 8,680 on 2026-09-15, the same +1 as the exposure counter:
    # `SearchThresholds` is both rendered and documented.
    # 8,680 -> 8,693 on 2026-09-15: their 13 documented, rendered callables.
    # 8,693 -> 9,042 on 2026-09-20; the inventory's note accounts for it.
    validation_functions = {
        f"spacr.timeflows_validation.{name}" for name in (
            "check_pair_holdout", "score_pair", "scramble", "summarise",
            "temporal_assignment_policy", "validate_timeflows",
        )
    }
    assert validation_functions <= rendered_documented_callables.keys()
    pipeline_callables = {
        "spacr.qt.widgets.pipeline_details.PipelineDetails",
        "spacr.qt.widgets.pipeline_details.PipelineDetails.select_element",
        "spacr.qt.widgets.pipeline_details.PipelineDetails.set_pipeline",
        "spacr.qt.widgets.pipeline_details.PipelineDetails.toPlainText",
        "spacr.qt.widgets.sample_project.pathway_graph",
        "spacr.qt.widgets.workflow_diagram.diagram_splitter",
    }
    assert pipeline_callables <= rendered_documented_callables.keys()
    incoming_callables = {
        "spacr.inference_augmentation.predict_augmented",
        "spacr.inference_augmentation.transforms_for",
        "spacr.qt.widgets.cursor_policy.arrow_cursor",
        "spacr.qt.widgets.cursor_policy.install_cursor_policy",
        "spacr.qt.widgets.cursor_zoom.zoom_at_pointer",
        "spacr.qt.widgets.make_masks_help.install_make_masks_help",
        "spacr.schema.object_type_summary",
    }
    assert incoming_callables <= rendered_documented_callables.keys()
    quality_and_host_callables = {
        "spacr.updater.launch_updated_app",
        "spacr.qt.widgets.sample_project.SampleProjectDialog.eventFilter",
        "spacr.host_pathogen.analyze_host_pathogen",
        "spacr.host_pathogen.default_settings",
        "spacr.host_pathogen.summarize_tables",
        "spacr.host_pathogen.vacuole_links",
        "spacr.image_quality.assess_image",
        "spacr.image_quality.ensure_no_retained_measurements",
        "spacr.image_quality.excluded_fields",
        "spacr.image_quality.filter_batch",
        "spacr.image_quality.quality_policy",
        "spacr.image_quality.screen_fields",
    }
    assert quality_and_host_callables <= rendered_documented_callables.keys()
    classification_callables = {
        f"spacr.classification_pixels.{name}" for name in (
            "checkpoint_policy", "initialization_policy", "loader_policy",
            "read_classification_image", "training_preprocessing", "validate_policy",
        )
    }
    assert classification_callables <= rendered_documented_callables.keys()
    example_callables = {
        f"spacr.host_pathogen_example.{name}" for name in (
            "example_folder", "is_present", "build_example", "main",
        )
    }
    assert example_callables <= rendered_documented_callables.keys()
    preview_callables = {
        'spacr.host_pathogen_preview.preview_fields',
        'spacr.host_pathogen_preview.preview_field',
        'spacr.qt.widgets.cell_montage_view.CellMontageView.cancel_loading',
        'spacr.qt.widgets.host_pathogen_preview.HostPathogenPreviewPanel',
        'spacr.qt.widgets.host_pathogen_preview.build_host_pathogen_preview_card',
        'spacr.qt.widgets.host_pathogen_preview.fill_host_pathogen_preview_card',
        *(f'spacr.qt.widgets.host_pathogen_preview.HostPathogenPreviewPanel.{name}'
          for name in ('apply_settings', 'closeEvent', 'load_source_async',
                       'preview_running', 'run_preview', 'shutdown')),
    }
    assert preview_callables <= rendered_documented_callables.keys()
    current_additions = {
        "spacr.qt.hidpi.screen_for_widget",
        'spacr.qt.widgets.toggle.Toggle.heightForWidth',
        'spacr.qt.widgets.toggle.Toggle.minimumSizeHint',
        "spacr.qt.widgets.save_figure_dialog.SaveFigureDialog.eventFilter",
        'spacr._parascape.check_parascape_update',
        'spacr._parascape.upgrade_parascape',
        'spacr.plaque_growth.estimate_page',
        'spacr.plaque_growth.estimates_from_settings',
        'spacr.plaque_growth.largest_quarter',
        'spacr.point_spread.PSF',
        'spacr.point_spread.PSF.array',
        'spacr.point_spread.PSF.provenance',
        'spacr.point_spread.PSFResult',
        'spacr.point_spread.ProcessingCancelled',
        'spacr.point_spread.apply_psf',
        'spacr.point_spread.gaussian_psf',
        'spacr.point_spread.load_psf',
        'spacr.point_spread.measured_psf',
        'spacr.psf_measurement.measurement_psf_record',
        'spacr.psf_measurement.measurement_psf_signature',
        'spacr.psf_measurement.measurement_resume_settings',
        'spacr.psf_measurement.prepare_measurement_psf',
        'spacr.psf_measurement.validate_measurement_psf_history',
        'spacr.psf_pipeline.PSFPlan',
        'spacr.psf_pipeline.PSFPlan.apply',
        'spacr.psf_pipeline.PSFPlan.provenance',
        'spacr.psf_pipeline.prepare_psf',
        'spacr.psf_pipeline.validate_psf_resume',
        'spacr.qt.screens.train_cellpose.CellposeWorkbenchScreen.closeEvent',
        'spacr.qt.parascape.ParaScapeUpdateCheckDialog',
        'spacr.qt.parascape.ParaScapeUpdateCheckDialog.closeEvent',
        'spacr.qt.parascape.ParaScapeUpdateCheckDialog.reject',
        'spacr.qt.widgets.live_preview.LivePreviewPanel.cancel_preview',
        'spacr.qt.widgets.plaque_preview.PlaquePreviewPanel.set_preview_busy',
    }
    assert current_additions <= rendered_documented_callables.keys()
    # 2026-09-25: the 109 implementation-session (502-513) callables named at
    # the callable inventory. plaque_preview.render_cellprob moved to
    # segmentation_views, so `prior` restores it.
    session_callables = {
        *(f'spacr.qt.preferences.{name}'
          for name in ('get_refresh_news', 'get_tooltips_enabled',
                       'set_refresh_news', 'set_tooltips_enabled')),
        *(f'spacr.qt.screens.annotate.{name}'
          for name in ('badge_colors', 'grid_that_fits', 'verdict_contradicts')),
        *(f'spacr.qt.screens.measure_inputs.MeasureInputsScreen.{name}'
          for name in ('done', 'stop_the_runners')),
        *(f'spacr.qt.tooltip_policy.{name}'
          for name in ('install_tooltip_policy', 'invalidate_tooltip_policy',
                       'tooltip_policy', 'tooltip_text_for',
                       'tooltips_enabled', 'uninstall_tooltip_policy')),
        'spacr.qt.widgets.eliding.ProgressLine',
        *(f'spacr.qt.widgets.eliding.ProgressLine.{name}'
          for name in ('count_text', 'detail_text', 'displayed_text', 'format',
                       'isTextVisible', 'maximum', 'minimum', 'percent',
                       'reset', 'setFormat', 'setMaximum', 'setMinimum',
                       'setRange', 'setTextVisible', 'setValue', 'set_detail',
                       'text', 'value')),
        'spacr.qt.widgets.home.HomePage.apply_release_news',
        *(f'spacr.qt.widgets.home.NewsPanel.{name}'
          for name in ('apply_releases', 'merge_releases', 'showEvent')),
        *(f'spacr.qt.widgets.live_preview.LivePreviewPanel.{name}'
          for name in ('comparable_masks', 'comparison_layers',
                       'open_mask_comparison', 'show_comparison')),
        *(f'spacr.qt.widgets.mask_comparison.{name}'
          for name in ('Layer', 'MaskComparisonDialog', 'composite',
                       'layer_rgb')),
        *(f'spacr.qt.widgets.mask_comparison.MaskComparisonDialog.{name}'
          for name in ('chosen', 'listed', 'move', 'rows')),
        *(f'spacr.qt.widgets.picture_export.{name}'
          for name in ('as_image', 'ask_where_to_save', 'build_menu',
                       'choose_format', 'install_picture_save', 'picture_dpi',
                       'preferred_suffix', 'save_as', 'save_picture',
                       'suggested_name')),
        *(f'spacr.qt.widgets.plaque_preview.OverlayStyle.{name}'
          for name in ('as_dict', 'from_dict')),
        *(f'spacr.qt.widgets.plaque_preview.PlaquePreviewPanel.{name}'
          for name in ('ruler_active', 'ruler_microns_per_pixel',
                       'save_picture', 'views')),
        *(f'spacr.qt.widgets.plaque_preview.{name}'
          for name in ('box_thickness_for', 'boxed_picture',
                       'load_overlay_style', 'session_style',
                       'store_overlay_style')),
        *(f'spacr.qt.widgets.segmentation_views.{name}'
          for name in ('PictureCanvas', 'SegmentationViews', 'boundary_of',
                       'cell_probability', 'label_palette', 'per_object',
                       'picture_name_of', 'render_cellprob', 'render_flows',
                       'render_labels', 'render_overlay', 'to_qpixmap',
                       'to_rgb8')),
        *(f'spacr.qt.widgets.segmentation_views.PictureCanvas.{name}'
          for name in ('picture', 'picture_name', 'set_picture_name')),
        *(f'spacr.qt.widgets.segmentation_views.SegmentationViews.{name}'
          for name in ('arrays', 'is_showing_message', 'make_selector',
                       'message_text', 'picture', 'picture_name', 'refresh',
                       'rendered', 'set_arrays', 'set_renderer', 'set_view',
                       'show_message', 'show_picture', 'view', 'views')),
        *(f'spacr.suggest.{name}'
          for name in ('ensure_verdict_column', 'fetch_verdicts',
                       'judgement_counts', 'rejected_suggestions',
                       'verdict_column')),
        *(f'spacr.updater.{name}'
          for name in ('fetch_release_notes', 'news_cache_path')),
    }
    assert len(session_callables) == 109
    assert session_callables <= rendered_documented_callables.keys()
    # The ten that arrived with the rebase on b84c3441c (item 475 and the
    # PSF/detect chain work), named at the callable inventory.
    rebase_callables = {
        *(f'spacr.psf_pipeline.{name}'
          for name in ('apply_chain', 'chain_problems', 'prepare_chain',
                       'processing_requested')),
        'spacr.qt.detect_chain.chain_settings',
        'spacr.qt.detect_chain.setting_name',
        'spacr.qt.model_install.SpotDetectorCombo',
        'spacr.qt.model_install.SpotDetectorCombo.refresh',
        'spacr.qt.model_install.SpotDetectorCombo.setCurrentText',
        'spacr.qt.screens.make_masks.MakeMasksScreen.mask_settings',
    }
    assert rebase_callables <= rendered_documented_callables.keys()
    # The 47 from nightly 03a02c3b8, named at the callable inventory.
    merged_callables = {
        *(f'spacr.point_spread.{name}'
          for name in ('Objective', 'OpticalValue', 'describe_optics',
                       'fill_psf_settings', 'image_optics_metadata',
                       'infer_optics', 'lateral_fwhm_um', 'objective',
                       'pixel_size_um')),
        'spacr.qt.dnd.DropHandler.apply_all',
        *(f'spacr.qt.dnd_handlers.{name}'
          for name in ('CellposeFolderDropHandler', 'PlaqueDropHandler',
                       'plaque_selection_folder')),
        *(f'spacr.qt.dnd_handlers.CellposeFolderDropHandler.{name}'
          for name in ('accepts_multiple', 'apply_all', 'can_accept',
                       'error_message')),
        *(f'spacr.qt.dnd_handlers.MakeMasksDropHandler.{name}'
          for name in ('accepts_multiple', 'apply_all')),
        *(f'spacr.qt.dnd_handlers.PlaqueDropHandler.{name}'
          for name in ('accepts_multiple', 'apply', 'apply_all', 'can_accept',
                       'error_message', 'suggest_alternatives')),
        *(f'spacr.qt.mask_engine.{name}'
          for name in ('FailedBound', 'ObjectRemoval', 'apply_filters',
                       'canonical_property', 'filter_properties',
                       'filter_removals', 'filters_need_intensity',
                       'legacy_filters', 'normalise_filters',
                       'property_needs_intensity', 'settings_filters')),
        'spacr.qt.screens.make_masks.MakeMasksScreen.open_paths',
        'spacr.qt.screens.make_masks.ObjectFilterList',
        *(f'spacr.qt.screens.make_masks.ObjectFilterList.{name}'
          for name in ('add_filter', 'filters', 'offered', 'remove_filter',
                       'rows', 'set_bounds', 'set_filter', 'set_filters',
                       'set_intensity_available')),
    }
    assert len(merged_callables) == 47
    assert merged_callables <= rendered_documented_callables.keys()
    # 2026-09-26: the 59 public callables nightly 88a0ee002 added after
    # 4f6c58418, named by item at the callable inventory.
    final_pass_callables = {
        *(f'spacr.attribution.{name}'
          for name in ('applicable_methods', 'architecture_kind',
                       'cam_type_applicability', 'cam_type_choices',
                       'chefer_relevance', 'method_applicability',
                       'resolve_cam_type')),
        'spacr.curation.MaskCuration.delete_object',
        'spacr.permutation_qc.plot_residual_by_position',
        'spacr.permutation_qc.write_permutation_qc',
        'spacr.qt.live_zoom.ColumnTextScale',
        *(f'spacr.qt.live_zoom.ColumnTextScale.{name}'
          for name in ('eventFilter', 'register', 'reset', 'restyle',
                       'restyle_all', 'root_of', 'roots', 'scale',
                       'set_scale')),
        *(f'spacr.qt.live_zoom.{name}'
          for name in ('font_size_rules', 'install_column_text_scale',
                       'register_text_column', 'scaled_font_sheet')),
        'spacr.qt.mask_engine.object_filter_area_floor',
        'spacr.qt.mask_engine.parse_object_filters',
        'spacr.qt.organisms.workflow',
        *(f'spacr.qt.preferences.{name}'
          for name in ('get_dock_width', 'get_runtime_text_scale',
                       'set_dock_width', 'set_runtime_text_scale')),
        *(f'spacr.qt.prerun.{name}'
          for name in ('DiameterDialog', 'diameter_dialog',
                       'diameter_screen_of')),
        'spacr.qt.screens.model_explanation.ExplainCvPanel.importance_methods',
        'spacr.qt.screens.organism_screen.OrganismScreen.open_workflow',
        'spacr.qt.screens.organism_screen.open_workflow',
        'spacr.qt.screens.settings_model.SettingsWidgets.organelle_keys_to_spawn',
        'spacr.qt.screens.settings_model.SettingsWidgets.spawn_organelle_slots',
        *(f'spacr.qt.settings_search.SettingsSearchBar.{name}'
          for name in ('minimumSizeHint', 'resizeEvent', 'sizeHint')),
        'spacr.qt.widgets.console_panel.ConsolePanel.apply_column_text_scale',
        *(f'spacr.qt.widgets.dock.Dock.{name}'
          for name in ('clamp_width', 'column_width', 'set_column_width')),
        'spacr.qt.widgets.dock.DockEdge',
        *(f'spacr.qt.widgets.dock.DockEdge.{name}'
          for name in ('enterEvent', 'leaveEvent', 'mouseDoubleClickEvent',
                       'mouseMoveEvent', 'mousePressEvent',
                       'mouseReleaseEvent', 'paintEvent',
                       'retranslate_dynamic_content')),
        'spacr.qt.widgets.image_ruler.ImageRuler.calibrate_from_file',
        'spacr.qt.widgets.model_share.central_contribute',
        'spacr.surrogate.importance_method_availability',
        'spacr.surrogate.rank_feature_importance',
    }
    assert len(final_pass_callables) == 59
    assert final_pass_callables <= rendered_documented_callables.keys()
    roi_callables = {
        f"spacr.mask_io.{name}" for name in (
            "object_polygons", "masks_to_geojson", "geojson_to_masks",
            "masks_to_roiset", "roiset_to_masks", "rle_encode", "rle_decode",
            "masks_to_coco", "coco_image_names", "coco_to_masks",
            "roi_format", "roi_suffix", "export_rois", "import_rois")
    } | {
        f"spacr.qt.screens.make_masks.MakeMasksScreen.{name}" for name in (
            "export_field_rois", "export_all_rois", "import_field_rois",
            "import_all_rois")
    }
    assert len(roi_callables) == 18
    assert roi_callables <= rendered_documented_callables.keys()
    # Item 662 adds exactly these four rendered public YOLO helpers.
    # Removing the named arrivals preserves the previous inventory pins.
    yolo_callables = {
        f"spacr.qt.mask_engine.{name}" for name in (
            "export_yolo_boxes", "load_yolo_boxes", "save_yolo_boxes",
            "yolo_box_lines")
    }
    assert len(yolo_callables) == 4
    assert yolo_callables <= rendered_documented_callables.keys()
    assert yolo_callables <= docs.keys()
    # Items 672/673 add exactly the 23 rendered callables of their API
    # arrival contract; removing them preserves the previous pins.
    import json
    volume_callables = set(json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "672_673_editable_volume_api_arrivals_2026-10-10.json").read_text(encoding="utf-8"))
        ) & rendered_documented_callables.keys()
    assert len(volume_callables) == 23
    prior = (rendered_documented_callables.keys() - incoming_callables
             - quality_and_host_callables - classification_callables - example_callables
             - preview_callables - current_additions - session_callables
                 - rebase_callables - merged_callables
                 - final_pass_callables - roi_callables - yolo_callables
                 - volume_callables
                 - {'spacr.qt.cpu_modes.puncta'}) | {
                 "spacr.qt.app.demo_label_for_app",
                 "spacr.qt.widgets.plaque_preview.render_cellprob"}
    # 9,442 -> 9,471 on 2026-09-25: item 523 plus nightly b315c0342's rows.
    # 9,471 -> 9,482 with item 528's eleven.
    # 9,482 -> 9,480 on 2026-09-26: prerun's diameter_panel and
    # install_diameter_panel retired (533); the 59 arrivals are named above.
    # 9,481 with item 588's mask_engine.fill_label_holes.
    # 9,481 -> 9,506 with item 570's 25 hit-scoring callables, named at the
    # callable total.
    # +4 each with items 544 and 573's four spacr.run_journal callables.
    # +58 each with item 593's callables, named at the callable total.
    # 9,568 -> 9,579 on 2026-09-29 with item 600's 11 callables.
    # Item 684: +2 (snap_window, set_click_ripples).
    # Item 690: +10, the callables of 690_tem_api_arrivals_2026-10-11.json.
    # Items 685, 534 and 691: subtracted through their dated API contracts.
    contract_callables = set()
    for contract in ("685_model_zoo_api_arrivals_2026-10-11.json",
                     "534_spatial_api_arrivals_2026-10-11.json",
                     "691_mitonet_api_arrivals_2026-10-11.json",
                     "692_three_d_mask_drawing_api_arrivals_2026-10-11.json",
                     "prefs_apply_api_arrivals_2026-10-12.json",
                     "655_accessibility_api_arrivals_2026-10-12.json",
                     "673_volume_in_container_api_arrivals_2026-10-12.json",
                     "693_export_settings_api_arrivals_2026-10-12.json",
                     "144_regression_response_api_arrivals_2026-10-12.json",
                     "694_startup_splash_api_arrivals_2026-10-12.json",
                     "695_startup_sequence_api_arrivals_2026-10-12.json",
                     "model_cards_api_arrivals_2026-10-12.json",
                     "mask_live_filter_debounce_api_arrivals_2026-10-13.json",
                     "console_warm_notice_glyphs_api_arrival_2026-10-13.json",
                     "quit_and_warmup_api_arrivals_2026-10-13.json",
                     "700_anonymous_reports_client_api_arrivals_2026-10-14.json",
                     "700_ai_summary_and_saved_answers_api_arrivals_2026-10-15.json",
                     "673_napari_true3d_api_arrivals_2026-10-15.json",
                     "673_true3d_gpu_api_arrivals_2026-10-16.json",
                     "673_wgpu_api_arrivals_2026-10-16.json",
                     "560_embedding_demo_api_arrivals_2026-10-16.json",
                     "705_volume_measure_api_arrivals_2026-10-16.json",
                     "706_object_detection_3d_api_arrivals_2026-10-17.json",
                     "560_dinov2_drop_in_api_arrivals_2026-10-17.json",
                     "560_cell_dino_checkpoints_api_arrivals_2026-10-18.json",
                     "703_background_update_and_uninstall_api_arrivals_2026-10-17.json",
                     "708_label_time_api_arrivals_2026-10-16.json",
                     "370_scorecard_states_and_export_api_arrivals_2026-10-15.json",
                     "install_cleanup_note_api_arrival_2026-10-14.json",
                     "thread_retire_api_arrivals_2026-10-13.json",
                     "dna_rain_change_event_api_arrival_2026-10-12.json",
                     "parascape_launcher_api_arrivals_2026-10-12.json",
                     "699_ssh_connection_worker_api_arrival_2026-10-14.json",
                     "reviewed_api_surface_arrivals_2026-10-15.json",
                     "561_classifier_api_arrivals_2026-10-15.json",
                     "180_session_figure_api_arrivals_2026-10-15.json",
                     "712_timelapse_test_data_api_arrivals_2026-10-18.json",
                     "thumbnail_popup_close_api_arrival_2026-10-21.json",
                     "538_718_calibrated_preview_and_metal_api_arrivals_2026-10-23.json",
                     "707_home_masthead_fit_api_arrival_2026-10-24.json",
                     "718_metal_reducer_method_api_arrivals_2026-10-24.json",
                     "718_metal_loader_iterator_api_arrival_2026-10-24.json",
                     "538_signed_cell_measurement_api_arrival_2026-10-24.json",
                     "707_api_help_label_size_hint_api_arrival_2026-10-24.json",
                     "707_background_imports_and_overview_defaults_api_arrivals_2026-10-25.json",
                     "733_easy_mode_api_arrivals_2026_10_26.json",
                     "733_navigator_ai_provider_api_arrival_2026-10-28.json",
                     "441_indexed_scanr_import_api_arrivals_2026-10-28.json",
                     "733_navigator_input_identity_api_arrival_2026-10-29.json",
                     "ops_phenotype_path_api_arrivals_2026-11-05.json",
                     "recruitment_confounders_api_arrivals_2026-11-05.json",
                     "assay_panels_api_arrivals_2026-11-06.json",
                     "assay_report_api_arrivals_2026-11-06.json",
                     "crop_window_gpu_governor_api_arrivals_2026-11-06.json",
                     "embed_store_api_arrivals_2026-11-06.json",
                     "moa_profiles_api_arrivals_2026-11-06.json",
                     "per_cell_export_api_arrivals_2026-11-07.json",
                     "integrate_1107_api_arrivals_2026-11-07.json",
                     "division_analysis_api_arrivals_2026-11-07.json",
                     "ops_ownership_flatfield_funk_api_arrivals_2026-11-07.json",
                     "854_ops_tvn_api_arrivals_2026-11-07.json",
                     "855_ops_clusters_api_arrivals_2026-11-07.json",
                     "856_ops_mitotic_api_arrivals_2026-11-07.json",
                     "864_867_division_units_bootstrap_api_arrivals_2026-11-08.json",
                     "750_public_datasets_api_arrivals_2026-11-08.json",
                     "751_published_reference_api_arrivals_2026-11-09.json",
                     "865_866_budding_prediction_api_arrivals_2026-11-09.json",
                     "795_moa_benchmark_api_arrivals_2026-11-09.json",
                     "871_911_bmc_paper_items_api_arrivals_2026-11-09.json",
                     "884_911_bmc_paper_items_2_api_arrivals_2026-11-10.json",
                     "912_917_bmc_paper_items_3_api_arrivals_2026-11-10.json",
                     "918_923_bmc_paper_items_4_api_arrivals_2026-11-11.json",
                     "annotate_jump_api_arrivals_2026-11-11.json",
                     "issue_186_png_list_annotations_api_arrivals_2026-11-11.json",
                     "gate_editor_png_list_annotations_api_arrivals_2026-11-12.json",
                     "890_917_bmc_paper_remaining_api_arrivals_2026-11-12.json",
                     "measure_profile_families_api_arrivals_2026-11-12.json",
                     "910_899_paper_remaining_api_arrivals_2026-11-12.json",
                     "928_929_ops_consensus_bench_api_arrivals_2026-11-12.json",
                     "930_ops_tile_affine_api_arrivals_2026-11-13.json",
                     "933_illumination_nuclear_flatfield_api_arrivals_2026-11-13.json",
                     "939_ops_decode_threshold_auto_api_arrivals_2026-11-13.json",
                     "937_aggregation_feature_defaults_api_arrivals_2026-11-13.json",
                     "936_940_stitch_core_api_arrivals_2026-11-13.json",
                     "934_measure_ops_features_api_arrivals_2026-11-13.json",
                     "stage3_hybrid_profile_api_arrivals_2026-11-13.json",
                     "938_run_progress_api_arrivals_2026-11-13.json",
                     "941_measure_optional_families_api_arrivals_2026-11-13.json",
                     "945_ops_large_site_mask_vram_api_arrivals_2026-11-14.json",
                     "938_progress_reporters_api_arrivals_2026-11-14.json",
                     "942_ops_autotune_api_arrivals_2026-11-14.json",
                     "949_ops_fdr_calibration_api_arrivals_2026-11-16.json",
                     "955_ops_fdr_sweep_api_arrivals_2026-11-16.json",
                     "957_make_masks_point_mode_api_arrivals_2026-11-15.json",
                     "948_ops_pairs_consensus_api_arrivals_2026-11-15.json",
                     "965_ops_large_site_r2_nuclei_api_arrivals_2026-11-16.json",
                     "969_ops_settings_layout_api_arrivals_2026-11-17.json",
                     "figprefs_pipeline_figures_api_arrivals_2026-11-19.json",
                     "figstyle_spacr_graphs_api_arrivals_2026-11-19.json",
                     "graphstyle_g1_api_arrivals_2026-11-23.json",
                     "973_ops_voyager3_api_arrivals_2026-11-17.json",
                     "968_ops_power_sim_api_arrivals_2026-11-17.json",
                     "974_spacr_store_api_arrivals_2026-11-17.json",
                     "964_ops_feature_screen_api_arrivals_2026-11-17.json",
                     "codex_issues_1119_api_arrivals_2026-11-19.json",
                     "987b_mask_batches_api_arrivals_2026-11-20.json",
                     "993_cli_preflight_reporting_api_arrivals_2026-11-20.json",
                     "992_ops_maxproj_api_arrivals_2026-11-20.json",
                     "990_ops_cell_cycle_api_arrivals_2026-11-21.json",
                     "1006_ops_flatfield_channel_fit_api_arrivals_2026-11-21.json",
                     "998_cpg_measure_api_arrivals_2026-11-20.json",
                     "cachepos_ops_field_cache_api_arrivals_2026-11-20.json",
                     "983_ome_zarr_images_and_crops_api_arrivals_2026-11-19.json",
                     "985_ome_zarr_convert_api_arrivals_2026-11-19.json",
                     "x_ops_cellpose_shared_batches_api_arrivals_2026-11-20.json",
                     "w_mask_tracing_api_arrivals_2026-11-20.json",
                     "1002_settings_unknown_keys_api_arrivals_2026-11-20.json",
                     "1007_ome_zarr_ngff06_api_arrivals_2026-11-21.json",
                     "1008a_measure_block_families_api_arrivals_2026-11-21.json",
                     "1007c_ome_zarr_registration_api_arrivals_2026-11-21.json",
                     "1008b_colocalisation_otsu_api_arrivals_2026-11-21.json",
                     "1008c_cytoskeleton_api_arrivals_2026-11-21.json",
                     "1014_never_api_arrivals_2026-11-22.json",
                     "1007b_ome_zarr_upgrade_api_arrivals_2026-11-21.json",
                     "1007b_convert_upgrade_api_arrivals_2026-11-22.json",
                     "1013_neighbour_bleed_api_arrivals_2026-11-22.json"):
        entries = json.loads((pathlib.Path(__file__).resolve().parent
            / "data/release_contracts" / contract).read_text(encoding="utf-8"))
        if contract == "figstyle_spacr_graphs_api_arrivals_2026-11-19.json":
            entries = _current_graphstyle_api(entries)
        if contract == "703_background_update_and_uninstall_api_arrivals_2026-10-17.json":
            entries = _posix_update_prepared_key_move(entries)
        if contract == "538_718_calibrated_preview_and_metal_api_arrivals_2026-10-23.json":
            assert entries.keys() & rendered_documented_callables.keys() == {
                "spacr.metal_cellpose.training_context",
                "spacr.mps_reduce.MetalKMeans",
                "spacr.mps_reduce.MetalPCA",
                "spacr.torch_loader.ArrayDataLoader",
            }
        contract_callables |= set(entries)
    contract_callables |= set(json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "tutorial_cli_api_changes_2026-10-12.json").read_text(encoding="utf-8"))["added"])
    contract_callables |= help_arrivals.keys()
    from tests.omezarr_native_api_hooks import _omezarr_native_birth_arrivals
    contract_callables |= _omezarr_native_birth_arrivals().keys()
    assert not help_escape_arrivals.keys() & contract_callables
    contract_callables |= help_escape_arrivals.keys()
    assert not approval_callables & contract_callables
    contract_callables |= approval_callables
    from tests.phtables_store_api_hooks import _phtables_store_birth_arrivals
    contract_callables |= _phtables_store_birth_arrivals().keys()
    from tests.store_hardening_s0_api_hooks import _s0_birth_arrivals
    contract_callables |= _s0_birth_arrivals().keys()
    from tests.store_edit_log_s5_api_hooks import _s5_birth_arrivals
    contract_callables |= _s5_birth_arrivals().keys()
    from tests.cropstore_rule43_api_hooks import _current_cropstore_rule43_api
    contract_callables |= _current_cropstore_rule43_api().keys()
    from tests.complex_shap_api_hooks import _current_complex_shap_api
    contract_callables |= _current_complex_shap_api().keys()
    from tests.store_read_side_s6_api_hooks import _s6_birth_arrivals
    contract_callables |= _s6_birth_arrivals().keys()
    from tests.l3_api_hooks import _current_l3_api
    contract_callables |= _current_l3_api().keys()
    from tests.l4_api_hooks import _current_l4_api
    contract_callables |= _current_l4_api().keys()
    from tests.merge_1017_api_hooks import _current_1017_api
    contract_callables |= _current_1017_api().keys()
    from tests.genotype_1023_api_hooks import _current_1023_arrivals
    contract_callables |= _current_1023_arrivals().keys()
    from tests.l5_api_hooks import _current_l5_arrivals
    contract_callables |= _current_l5_arrivals().keys()
    from tests.api_docs_successor_hooks import _arrivals_api_docs_2026_12_25
    contract_callables |= _arrivals_api_docs_2026_12_25(_documentation_public_docstrings())[0].keys()
    prior = prior - contract_callables
    # Item 700, 2026-10-15: -23, the first-run setup's retired callables.
    # 2026-10-19: -1, FoldButton.paintEvent retired.
    # Item 600, 2026-10-19: -14, ChannelSortDialog and RegexWindow.
    # 2026-10-31: +8, the four functions and four methods named above.
    # 2026-11-01 items 748/749: +2, GateEditorPanel.run_cluster_in_background
    # and GateEditorScreen.save_graph_in_background.
    # 2026-11-01 item 749: +1, OrganismScreen.refresh_maturity_visibility.
    # 2026-11-03 item 749: +3, dock.SectionHeader.set_open, .event and .paintEvent.
    # 2026-11-05 items 791, 770, 771: +17, the seventeen new module-level functions.
    # 2026-11-24, unified-store step S6: -20, the Browser's SQLite handles
    # (s6_db_browser_sqlite_api_retirement_2026-11-24.json).
    # 2026-12-25 train 1632: -44, the retired callables of api_docs_arrivals_2026-12-25.json (BatchScreen and
    # BatchDropHandler, the screens' active_jobs and load_path, and nested helpers); its arrivals are subtracted above.
    assert len(prior - pipeline_callables) == 9604
    # Item 600, 2026-09-29: +11 callables (drop_classification, organize_for_measure).
    # Item 690: +10, as above.
    # Item 700: -23, as above.
    # 2026-10-19: -1, FoldButton.paintEvent retired.
    # Item 600, 2026-10-19: -14, as above.
    # 2026-11-01 items 748/749: +2, the two Gate Editor background routes.
    # 2026-11-01 item 749: +1, OrganismScreen.refresh_maturity_visibility.
    # 2026-11-03 item 749: +3, dock.SectionHeader.set_open, .event and .paintEvent.
    # 2026-11-05 items 791, 770, 771: +17, the seventeen new module-level functions.
    assert len(prior - pipeline_callables - validation_functions) == 9598
    # 9,522 -> 9,630 on 2026-09-25: +109 session_callables, -1 render_cellprob;
    # 9,640 with the ten rebase_callables; 9,687 with merged_callables.
    # 9,727 with item 528's eleven; 9,784 on 2026-09-26, +59 / -2.
    # 9,802 with item 545's eighteen roi_callables.
    # 9,802 -> 9,803 with item 588's mask_engine.fill_label_holes.
    # 9,803 -> 9,828 with item 570's 25.
    # 9,828 -> 9,832 with items 544 and 573's four.
    # 9,832 -> 9,890 with item 593's 58.
    # Item 600, 2026-09-29: +11 callables (drop_classification, organize_for_measure).
    # Item 684: +2 (snap_window, set_click_ripples).
    # Item 690: +10 rendered, the ten TEM callables of its arrival contract.
    # 2026-10-11: F534, item 685, N691 and N692 add only the rendered callables of
    # their dated arrival contracts; removing them preserves the pin.
    arrival_callables = set()
    for contract in ("534_spatial_api_arrivals_2026-10-11.json",
                     "685_model_zoo_api_arrivals_2026-10-11.json",
                     "691_mitonet_api_arrivals_2026-10-11.json",
                     "692_three_d_mask_drawing_api_arrivals_2026-10-11.json",
                     "prefs_apply_api_arrivals_2026-10-12.json",
                     "655_accessibility_api_arrivals_2026-10-12.json",
                     "673_volume_in_container_api_arrivals_2026-10-12.json",
                     "693_export_settings_api_arrivals_2026-10-12.json",
                     "144_regression_response_api_arrivals_2026-10-12.json",
                     "694_startup_splash_api_arrivals_2026-10-12.json",
                     "695_startup_sequence_api_arrivals_2026-10-12.json",
                     "model_cards_api_arrivals_2026-10-12.json",
                     "mask_live_filter_debounce_api_arrivals_2026-10-13.json",
                     "console_warm_notice_glyphs_api_arrival_2026-10-13.json",
                     "quit_and_warmup_api_arrivals_2026-10-13.json",
                     "700_anonymous_reports_client_api_arrivals_2026-10-14.json",
                     "700_ai_summary_and_saved_answers_api_arrivals_2026-10-15.json",
                     "673_napari_true3d_api_arrivals_2026-10-15.json",
                     "673_true3d_gpu_api_arrivals_2026-10-16.json",
                     "673_wgpu_api_arrivals_2026-10-16.json",
                     "560_embedding_demo_api_arrivals_2026-10-16.json",
                     "705_volume_measure_api_arrivals_2026-10-16.json",
                     "706_object_detection_3d_api_arrivals_2026-10-17.json",
                     "560_dinov2_drop_in_api_arrivals_2026-10-17.json",
                     "560_cell_dino_checkpoints_api_arrivals_2026-10-18.json",
                     "703_background_update_and_uninstall_api_arrivals_2026-10-17.json",
                     "708_label_time_api_arrivals_2026-10-16.json",
                     "370_scorecard_states_and_export_api_arrivals_2026-10-15.json",
                     "install_cleanup_note_api_arrival_2026-10-14.json",
                     "thread_retire_api_arrivals_2026-10-13.json",
                     "dna_rain_change_event_api_arrival_2026-10-12.json",
                     "parascape_launcher_api_arrivals_2026-10-12.json",
                     "699_ssh_connection_worker_api_arrival_2026-10-14.json",
                     "reviewed_api_surface_arrivals_2026-10-15.json",
                     "561_classifier_api_arrivals_2026-10-15.json",
                     "180_session_figure_api_arrivals_2026-10-15.json",
                     "712_timelapse_test_data_api_arrivals_2026-10-18.json",
                     "thumbnail_popup_close_api_arrival_2026-10-21.json",
                     "538_718_calibrated_preview_and_metal_api_arrivals_2026-10-23.json",
                     "707_home_masthead_fit_api_arrival_2026-10-24.json",
                     "718_metal_reducer_method_api_arrivals_2026-10-24.json",
                     "718_metal_loader_iterator_api_arrival_2026-10-24.json",
                     "538_signed_cell_measurement_api_arrival_2026-10-24.json",
                     "707_api_help_label_size_hint_api_arrival_2026-10-24.json",
                     "707_background_imports_and_overview_defaults_api_arrivals_2026-10-25.json",
                     "733_easy_mode_api_arrivals_2026_10_26.json",
                     "733_navigator_ai_provider_api_arrival_2026-10-28.json",
                     "441_indexed_scanr_import_api_arrivals_2026-10-28.json",
                     "733_navigator_input_identity_api_arrival_2026-10-29.json",
                     "ops_phenotype_path_api_arrivals_2026-11-05.json",
                     "recruitment_confounders_api_arrivals_2026-11-05.json",
                     "assay_panels_api_arrivals_2026-11-06.json",
                     "assay_report_api_arrivals_2026-11-06.json",
                     "crop_window_gpu_governor_api_arrivals_2026-11-06.json",
                     "embed_store_api_arrivals_2026-11-06.json",
                     "moa_profiles_api_arrivals_2026-11-06.json",
                     "per_cell_export_api_arrivals_2026-11-07.json",
                     "integrate_1107_api_arrivals_2026-11-07.json",
                     "division_analysis_api_arrivals_2026-11-07.json",
                     "ops_ownership_flatfield_funk_api_arrivals_2026-11-07.json",
                     "854_ops_tvn_api_arrivals_2026-11-07.json",
                     "855_ops_clusters_api_arrivals_2026-11-07.json",
                     "856_ops_mitotic_api_arrivals_2026-11-07.json",
                     "864_867_division_units_bootstrap_api_arrivals_2026-11-08.json",
                     "750_public_datasets_api_arrivals_2026-11-08.json",
                     "751_published_reference_api_arrivals_2026-11-09.json",
                     "865_866_budding_prediction_api_arrivals_2026-11-09.json",
                     "795_moa_benchmark_api_arrivals_2026-11-09.json",
                     "871_911_bmc_paper_items_api_arrivals_2026-11-09.json",
                     "884_911_bmc_paper_items_2_api_arrivals_2026-11-10.json",
                     "912_917_bmc_paper_items_3_api_arrivals_2026-11-10.json",
                     "918_923_bmc_paper_items_4_api_arrivals_2026-11-11.json",
                     "annotate_jump_api_arrivals_2026-11-11.json",
                     "issue_186_png_list_annotations_api_arrivals_2026-11-11.json",
                     "gate_editor_png_list_annotations_api_arrivals_2026-11-12.json",
                     "890_917_bmc_paper_remaining_api_arrivals_2026-11-12.json",
                     "measure_profile_families_api_arrivals_2026-11-12.json",
                     "910_899_paper_remaining_api_arrivals_2026-11-12.json",
                     "928_929_ops_consensus_bench_api_arrivals_2026-11-12.json",
                     "930_ops_tile_affine_api_arrivals_2026-11-13.json",
                     "933_illumination_nuclear_flatfield_api_arrivals_2026-11-13.json",
                     "939_ops_decode_threshold_auto_api_arrivals_2026-11-13.json",
                     "937_aggregation_feature_defaults_api_arrivals_2026-11-13.json",
                     "936_940_stitch_core_api_arrivals_2026-11-13.json",
                     "934_measure_ops_features_api_arrivals_2026-11-13.json",
                     "stage3_hybrid_profile_api_arrivals_2026-11-13.json",
                     "938_run_progress_api_arrivals_2026-11-13.json",
                     "941_measure_optional_families_api_arrivals_2026-11-13.json",
                     "945_ops_large_site_mask_vram_api_arrivals_2026-11-14.json",
                     "938_progress_reporters_api_arrivals_2026-11-14.json",
                     "942_ops_autotune_api_arrivals_2026-11-14.json",
                     "949_ops_fdr_calibration_api_arrivals_2026-11-16.json",
                     "955_ops_fdr_sweep_api_arrivals_2026-11-16.json",
                     "957_make_masks_point_mode_api_arrivals_2026-11-15.json",
                     "948_ops_pairs_consensus_api_arrivals_2026-11-15.json",
                     "965_ops_large_site_r2_nuclei_api_arrivals_2026-11-16.json",
                     "969_ops_settings_layout_api_arrivals_2026-11-17.json",
                     "figprefs_pipeline_figures_api_arrivals_2026-11-19.json",
                     "figstyle_spacr_graphs_api_arrivals_2026-11-19.json",
                     "graphstyle_g1_api_arrivals_2026-11-23.json",
                     "973_ops_voyager3_api_arrivals_2026-11-17.json",
                     "968_ops_power_sim_api_arrivals_2026-11-17.json",
                     "974_spacr_store_api_arrivals_2026-11-17.json",
                     "964_ops_feature_screen_api_arrivals_2026-11-17.json",
                     "codex_issues_1119_api_arrivals_2026-11-19.json",
                     "987b_mask_batches_api_arrivals_2026-11-20.json",
                     "993_cli_preflight_reporting_api_arrivals_2026-11-20.json",
                     "992_ops_maxproj_api_arrivals_2026-11-20.json",
                     "990_ops_cell_cycle_api_arrivals_2026-11-21.json",
                     "1006_ops_flatfield_channel_fit_api_arrivals_2026-11-21.json",
                     "998_cpg_measure_api_arrivals_2026-11-20.json",
                     "cachepos_ops_field_cache_api_arrivals_2026-11-20.json",
                     "983_ome_zarr_images_and_crops_api_arrivals_2026-11-19.json",
                     "985_ome_zarr_convert_api_arrivals_2026-11-19.json",
                     "x_ops_cellpose_shared_batches_api_arrivals_2026-11-20.json",
                     "w_mask_tracing_api_arrivals_2026-11-20.json",
                     "1002_settings_unknown_keys_api_arrivals_2026-11-20.json",
                     "1007_ome_zarr_ngff06_api_arrivals_2026-11-21.json",
                     "1008a_measure_block_families_api_arrivals_2026-11-21.json",
                     "1007c_ome_zarr_registration_api_arrivals_2026-11-21.json",
                     "1008b_colocalisation_otsu_api_arrivals_2026-11-21.json",
                     "1008c_cytoskeleton_api_arrivals_2026-11-21.json",
                     "1014_never_api_arrivals_2026-11-22.json",
                     "1007b_ome_zarr_upgrade_api_arrivals_2026-11-21.json",
                     "1007b_convert_upgrade_api_arrivals_2026-11-22.json",
                     "1013_neighbour_bleed_api_arrivals_2026-11-22.json"):
        entries = json.loads((pathlib.Path(__file__).resolve().parent
            / "data/release_contracts" / contract).read_text(encoding="utf-8"))
        if contract == "figstyle_spacr_graphs_api_arrivals_2026-11-19.json":
            entries = _current_graphstyle_api(entries)
        if contract == "703_background_update_and_uninstall_api_arrivals_2026-10-17.json":
            entries = _posix_update_prepared_key_move(entries)
        arrival_callables |= set(entries)
    arrival_callables |= set(json.loads((pathlib.Path(__file__).resolve().parent
        / "data/release_contracts"
        / "tutorial_cli_api_changes_2026-10-12.json").read_text(encoding="utf-8"))["added"])
    arrival_callables |= help_arrivals.keys()
    from tests.omezarr_native_api_hooks import _omezarr_native_birth_arrivals
    arrival_callables |= _omezarr_native_birth_arrivals().keys()
    assert not help_escape_arrivals.keys() & arrival_callables
    arrival_callables |= help_escape_arrivals.keys()
    assert not approval_callables & arrival_callables
    arrival_callables |= approval_callables
    from tests.phtables_store_api_hooks import _phtables_store_birth_arrivals
    arrival_callables |= _phtables_store_birth_arrivals().keys()
    from tests.store_hardening_s0_api_hooks import _s0_birth_arrivals
    arrival_callables |= _s0_birth_arrivals().keys()
    from tests.store_edit_log_s5_api_hooks import _s5_birth_arrivals
    arrival_callables |= _s5_birth_arrivals().keys()
    from tests.cropstore_rule43_api_hooks import _current_cropstore_rule43_api
    arrival_callables |= _current_cropstore_rule43_api().keys()
    from tests.complex_shap_api_hooks import _current_complex_shap_api
    arrival_callables |= _current_complex_shap_api().keys()
    from tests.store_read_side_s6_api_hooks import _s6_birth_arrivals
    arrival_callables |= _s6_birth_arrivals().keys()
    from tests.l3_api_hooks import _current_l3_api
    arrival_callables |= _current_l3_api().keys()
    from tests.l4_api_hooks import _current_l4_api
    arrival_callables |= _current_l4_api().keys()
    from tests.merge_1017_api_hooks import _current_1017_api
    arrival_callables |= _current_1017_api().keys()
    from tests.genotype_1023_api_hooks import _current_1023_arrivals
    arrival_callables |= _current_1023_arrivals().keys()
    from tests.l5_api_hooks import _current_l5_arrivals
    arrival_callables |= _current_l5_arrivals().keys()
    from tests.api_docs_successor_hooks import _arrivals_api_docs_2026_12_25
    arrival_callables |= _arrivals_api_docs_2026_12_25(docs)[0].keys()
    arrival_callables &= rendered_documented_callables.keys()
    # 2026-10-19: -1, FoldButton.paintEvent retired.
    # 2026-11-01 items 748/749: +2, GateEditorPanel.run_cluster_in_background
    # and GateEditorScreen.save_graph_in_background.
    # 2026-11-01 item 749: +1, OrganismScreen.refresh_maturity_visibility.
    # 2026-11-03 item 749: +3, dock.SectionHeader.set_open, .event and .paintEvent.
    # 2026-11-05 items 791, 770, 771: +17, the seventeen new module-level functions.
    # 2026-12-25 train 1632: -44, the retired callables of api_docs_arrivals_2026-12-25.json.
    assert len(rendered_documented_callables.keys() - yolo_callables
               - volume_callables - arrival_callables) == 9927
    # Item 700, 2026-10-15: 9,998 -> 9,975, the 23 retired setup callables.
    assert not _docstring_contract_differences(
        rendered_documented_callables, docs)

    # A key-only comparison would accept this exact evasion: the symbol is
    # still present, but its rendered class/constructor body is source-stale.
    synthetic_expected = {"spacr.Example": "class prose\nconstructor prose"}
    synthetic_stale = {"spacr.Example": "class prose"}
    differences = _docstring_contract_differences(
        synthetic_expected, synthetic_stale)
    assert len(differences) == 1
    assert differences[0].startswith("spacr.Example\0")


def test_generated_constructor_ivar_reduction_is_exact_and_rendered():
    """Freeze the 145 visible fields and four ordinary counterexamples."""
    items = list(_public_callables())
    rendered_docs = _documentation_public_docstrings()
    required_ivars = {
        item.symbol: frozenset(
            name.lstrip("*") for name in IVAR_FIELD.findall(item.docstring)
        ) & item.required_parameters
        for item in items
    }
    required_ivars = {
        symbol: names for symbol, names in required_ivars.items() if names
    }
    by_symbol = {item.symbol: item for item in items}
    generated = {
        symbol: names for symbol, names in required_ivars.items()
        if by_symbol[symbol].category in GENERATED_CONSTRUCTOR_CATEGORIES
    }
    ordinary = {
        symbol: names for symbol, names in required_ivars.items()
        if by_symbol[symbol].category not in GENERATED_CONSTRUCTOR_CATEGORIES
    }

    # 34 -> 36 on 2026-09-10: `ops_phenotype.Alignment` and
    # `ops_stitch.StitchedWell`, both dataclasses whose constructors
    # are generated and whose fields are therefore required ivars.
    # 36 -> 37 on 2026-09-13: `spacr.qt.screens.map_barcodes
    # .BarcodeSearchPlan`, a dataclass whose constructor is generated and
    # whose six fields -- anchor, fastq_files, other_samples, problem,
    # reference_tables, sample -- are therefore required ivars. Same shape as
    # the two 2026-09-10 additions above.
    # 37 -> 38 on 2026-09-13: `spacr.settings.BarcodeEntry`, and it did NOT
    # arrive -- it was already here. Commit ec3ee9132 rewrote its numpydoc
    # `Parameters` block as `:ivar:` fields so the prose would split into
    # translatable blocks, and `IVAR_FIELD` matches `:ivar name:` where it
    # matched nothing before. Only `name` is a required parameter; the other
    # six fields carry defaults, which is why one symbol brings one field.
    #
    #   A DOCSTRING FORMAT CHANGE MOVES THIS RATCHET, and that is the first
    #   time it has happened here -- every previous move was a dataclass
    #   arriving. Measured by set-differencing the symbol map against
    #   0e619178c rather than by subtracting totals: exactly one symbol added,
    #   none removed, no field set changed on any symbol present in both.
    # 2026-09-14: 38 -> 43, +5 / -0, all five spacr.curation_queue -- its
    # five dataclasses arriving with 396, which is a module landing rather
    # than a docstring format change.
    # 43 -> 44 on 2026-09-15: spacr.ops_cycles.AlignedField, the one
    # dataclass constructor 372 added, its fields documented as :ivar:.
    # 44 -> 53 on 2026-09-20, nine more documented dataclass
    # constructors from five days of modules; see the note at the
    # callable inventory above.
    # 53 -> 55 on 2026-09-21, +2 / -0 by set difference against 6ae5e1b36:
    # spacr.qt.make_masks_datasets.MaskDataset and
    # spacr.qt.widgets.plate_layout.PlateTemplate, two dataclasses that
    # arrived documenting their fields as :ivar:, ten required fields
    # between them. No field set changed on any symbol present in both.
    # FoldSection now documents its required body as retained state as well
    # as a constructor parameter. It is an ordinary constructor, so the
    # generated-constructor counts below remain unchanged.
    # 2026-09-23: PrimarySecondaryReport and SecondaryResult add two
    # namedtuple constructors and ten required fields, documented in
    # features/data/411_flowchart_secondary_inventory_2026-09-23.json.
    # 58 -> 60 on 2026-09-25, +2 / -0 by set difference against b84c3441c:
    # item 511's namedtuples mask_engine.FailedBound (5 required fields) and
    # ObjectRemoval (3), both in the GENERATED half; no other field set moved.
    # 60 -> 66 on 2026-09-28, +6 / -0, item 593's dataclasses with required
    # fields: channel_sorting's ParsedName, SetName, PlanRow, SortPlan and
    # ApplyResult, and folder_consolidation's ConsolidationResult.
    # 66 -> 67 on 2026-09-29, +1 / -0, item 600's DropClassification
    # (one required field, kind).
    # 67 -> 68 on 2026-11-13, +1 / -0, item 936's
    # spacr.stitch_core.StripRegistration (six required fields).
    # 68 -> 69 on 2026-11-15, +1 / -0, item 957's
    # spacr.point_annotation.Point (two required fields, x and y).
    assert len(required_ivars) == 69
    # 156 -> 165 on 2026-09-10: nine fields across Alignment and
    # StitchedWell, the two dataclasses the count above admitted.
    # 165 -> 171, +6: the six fields of `BarcodeSearchPlan` named above.
    # The symbol count moved by one and the field count by six, which is the
    # pair worth asserting -- one moving without the other would mean a
    # dataclass changed shape rather than arrived.
    # 171 -> 172, +1: `BarcodeEntry`'s `name`, per the note above.
    # 172 -> 192, +20 fields across the five spacr.curation_queue
    # dataclasses added above. Set-differenced: five symbols added, none
    # removed, and NO FIELD SET CHANGED on any symbol present in both --
    # which is what distinguishes a module arriving from a docstring format
    # change, the two events this pair of ratchets exists to tell apart.
    # 192 -> 198 on 2026-09-15, +6: AlignedField's fields without a default
    # (stack, kept, refused, missing, channel_shifts, cycle_shifts).
    # 198 -> 217 on 2026-09-20, the fields of the nine new documented
    # dataclass constructors.
    # 238 -> 246, +8: FailedBound's and ObjectRemoval's fields.
    # 246 -> 262, +16: item 593's ParsedName (2), SetName (3), PlanRow (5),
    # SortPlan (2), ApplyResult (2) and ConsolidationResult (2).
    # 262 -> 263 on 2026-09-29: item 600's DropClassification.kind.
    # 263 -> 269 on 2026-11-13: StripRegistration's dy, dx, peak_ratio, ncc,
    # accepted and backend (item 936).
    # 269 -> 271 on 2026-11-15: Point's x and y (item 957).
    assert sum(map(len, required_ivars.values())) == 271
    # 30 -> 32 and 145 -> 154: Alignment and StitchedWell again, with
    # their nine fields between them.
    # 32 -> 33 and 154 -> 160: `BarcodeSearchPlan` and its six fields. The
    # whole of the 36 -> 37 move above is in the GENERATED half, which is
    # what makes it a dataclass arriving rather than an ordinary callable
    # growing `:ivar:` fields -- the ordinary counterexamples below are
    # unchanged, and they are the control.
    # 33 -> 34 and 160 -> 161: `BarcodeEntry`. The whole move is again in the
    # GENERATED half and the ordinary counterexamples below are untouched,
    # which is the control that says a dataclass was admitted rather than an
    # ordinary callable growing `:ivar:` fields.
    # 34 -> 39, the five spacr.curation_queue dataclasses whose generated
    # constructor docstring is reduced to :ivar: fields.
    # 39 -> 40 on 2026-09-15: AlignedField, wholly in the GENERATED half.
    # 40 -> 48 on 2026-09-20, the new documented dataclass constructors.
    # 52 -> 54 on 2026-09-25: FailedBound and ObjectRemoval.
    # 54 -> 60 on 2026-09-28: item 593's six dataclasses with required
    # fields, wholly in the GENERATED half.
    # 60 -> 61 on 2026-09-29: item 600's DropClassification.
    # 62 -> 63 on 2026-11-15: item 957's spacr.point_annotation.Point.
    assert len(generated) == 63
    # 161 -> 181, the 20 fields of the five curation_queue dataclasses.
    # 181 -> 187 on 2026-09-15, +6: the same six AlignedField fields.
    # 187 -> 204 on 2026-09-20, moving with the generated constructors.
    # 224 -> 232, the same eight fields.
    # 232 -> 248, the same sixteen fields.
    # 248 -> 249 with it (its one required field, kind).
    # 255 -> 257 on 2026-11-15: Point's x and y (item 957).
    assert sum(map(len, generated.values())) == 257
    # `dataclass_constructor` 31 -> 32: `BarcodeSearchPlan`. The namedtuple
    # bucket is unchanged, which is the part worth asserting -- a namedtuple
    # arriving here would be a different event.
    assert Counter(by_symbol[symbol].category for symbol in generated) == {
        # 32 -> 33: `BarcodeEntry`, a dataclass. The namedtuple bucket is
        # unchanged, which is the part worth asserting.
        # 33 -> 38: the five spacr.curation_queue dataclasses. The namedtuple
        # bucket is unchanged, which is the part worth asserting -- a
        # namedtuple arriving here would be a different event.
        # 38 -> 39 on 2026-09-15: spacr.ops_cycles.AlignedField.
        # 39 -> 44 on 2026-09-20, five more dataclasses.
        # 46 -> 52 on 2026-09-28: item 593's six dataclasses.
        # 52 -> 53 on 2026-09-29: item 600's DropClassification.
        # 53 -> 54 on 2026-11-13: item 936's StripRegistration.
        # 54 -> 55 on 2026-11-15: item 957's Point.
        "dataclass_constructor": 55,
        # 1 -> 4 on 2026-09-20. THE BUCKET THE COMMENT ABOVE SAYS IS THE
        # PART WORTH ASSERTING HAS MOVED: three namedtuples now generate
        # ivar prose where one did. That is a different event from a
        # dataclass arriving, and it is named here rather than absorbed
        # into the total. 6 -> 8 on 2026-09-25: FailedBound, ObjectRemoval.
        "namedtuple_constructor": 8,
    }
    assert Counter(
        by_symbol[symbol].category
        for symbol in generated
        for _name in generated[symbol]
    ) == {
        # 149 -> 155: the six fields of `BarcodeSearchPlan`. The namedtuple
        # bucket is unchanged.
        # 155 -> 156: `BarcodeEntry`'s one required field, `name`.
        # 156 -> 176 on 2026-09-14: the 20 required fields across the five
        # spacr.curation_queue dataclasses. The namedtuple bucket is unchanged.
        # +6 on 2026-09-15: AlignedField's six fields without a default.
        # 182 -> 190 on 2026-09-20, and the namedtuple bucket moved too
        # (5 -> 14), which the comments above say is the part worth
        # asserting: these are namedtuple fields, not dataclass ones.
        # 200 -> 216 on 2026-09-28: item 593's sixteen required fields.
        # 216 -> 217 on 2026-09-29: DropClassification.kind (item 600).
        # 217 -> 223 on 2026-11-13: StripRegistration's six (item 936).
        # 223 -> 225 on 2026-11-15: Point's x and y (item 957).
        "dataclass_constructor": 225,
        # 24 -> 32 on 2026-09-25: the eight namedtuple fields above.
        "namedtuple_constructor": 32,
    }
    # 4 -> 5 on 2026-09-20, one more ordinary class whose __init__
    # documents its parameters as :ivar:.
    assert len(ordinary) == 6
    # 11 -> 13 on 2026-09-20, with the fifth ordinary class above.
    assert sum(map(len, ordinary.values())) == 14
    assert {
        by_symbol[symbol].category for symbol in ordinary
    } == {"constructor"}

    remaining = {
        symbol: _missing_required_parameters(by_symbol[symbol])
        for symbol in generated
    }
    # 30 -> 32, tracking `generated` above: every generated constructor
    # still documents every required field, which is what the zero on
    # the next line asserts and is the point of this test.
    # 32 -> 33, tracking `generated` above: every generated constructor
    # still documents every required field, which is what the zero on the
    # next line asserts and is the point of this test.
    # 33 -> 34, tracking `generated` above.
    # 34 -> 39 on 2026-09-14, tracking `generated` above: every one of the
    # five new curation_queue constructors documents every required field,
    # which is what the zero on the next line asserts.
    # 39 -> 40 on 2026-09-15, tracking `generated`: AlignedField documents
    # every required field, which the zeros below still assert.
    # 40 -> 48 on 2026-09-20, tracking `generated`. The two zeros below
    # are unchanged, which is the assertion that matters: every one of
    # the eight new constructors documents every required field.
    # 52 -> 54 on 2026-09-25, tracking `generated`: FailedBound and
    # ObjectRemoval document every required field; the zeros still hold.
    # 54 -> 60 on 2026-09-28, tracking `generated`: item 593's six
    # dataclasses document every required field; the zeros still hold.
    # 60 -> 61 with item 600's DropClassification.
    # 61 -> 62 with item 936's StripRegistration.
    # 62 -> 63 with item 957's Point.
    assert sum(not names for names in remaining.values()) == 63
    assert sum(bool(names) for names in remaining.values()) == 0
    assert sum(map(len, remaining.values())) == 0
    assert all(
        rendered_docs[symbol] == by_symbol[symbol].docstring
        for symbol in generated
    )
    # An ordinary constructor's ``:ivar:`` never supplies parameter credit.
    # It may coexist with a real ``:param:`` field, as FilenameMapper now
    # deliberately documents both construction and retained state.
    assert all(
        names - _documented_parameter_names(by_symbol[symbol].docstring)
        <= _missing_required_parameters(by_symbol[symbol])
        for symbol, names in ordinary.items()
    )


def test_callable_api_doc_alias_validation_rejects_contract_mutations():
    """A reviewed alias is unusable after any signature or prose drift."""
    canonical = _PublicCallable(
        symbol="spacr.synthetic.Base.apply",
        category="method",
        parameters=frozenset({"payload", "optional"}),
        required_parameters=frozenset({"payload"}),
        docstring=":param payload: Canonical source prose.",
        accepted_documented_parameters=frozenset({"payload", "optional"}),
        variant_count=1,
        docless_variant_count=0,
        constructor_prose_variant_count=0,
    )
    alias = replace(
        canonical,
        symbol="spacr.synthetic.Child.apply",
        docstring="",
    )
    aliases = {alias.symbol: canonical.symbol}
    rendered_docs = {
        canonical.symbol: canonical.docstring,
        alias.symbol: canonical.docstring,
    }
    assert _validated_callable_api_doc_aliases(
        [canonical, alias], rendered_docs, aliases,
    ) == aliases

    signature_mutations = (
        replace(alias, parameters=frozenset({"renamed", "optional"})),
        replace(alias, required_parameters=frozenset()),
        replace(alias, accepted_documented_parameters=frozenset({"payload"})),
        replace(alias, accepts_arbitrary_keywords=True),
    )
    for mutated_alias in signature_mutations:
        with pytest.raises(AssertionError, match="signature differs"):
            _validated_callable_api_doc_aliases(
                [canonical, mutated_alias], rendered_docs, aliases,
            )

    mutated_docs = dict(rendered_docs)
    mutated_docs[alias.symbol] = "Different rendered prose."
    with pytest.raises(AssertionError, match="prose differs"):
        _validated_callable_api_doc_aliases(
            [canonical, alias], mutated_docs, aliases,
        )


def test_callable_api_doc_alias_reduction_is_exact():
    """Deduplicate only current rendered aliases; keep canonical debt live."""
    items = list(_public_callables())
    by_symbol = {item.symbol: item for item in items}
    declared_aliases = _documentation_api_doc_aliases()
    callable_aliases = _validated_callable_api_doc_aliases(
        items,
        _documentation_public_docstrings(),
        declared_aliases,
    )

    # 113 -> 19 on 2026-09-04. An alias exists so an UNDOCUMENTED override
    # borrows its base class's text; 94 of them were drop-handler methods
    # that now say what THEY do, so the borrowing is not merely unnecessary,
    # it would hide the specific answer behind the generic one.
    assert len(declared_aliases) == 0
    assert len(callable_aliases) == 0
    # EMPTY NOW. These six were properties whose alias made them borrow
    # `Layer`'s text; documenting `spacr.layers` gave each its own, so both
    # registries hold the same two entries and neither has a symbol the
    # other lacks.
    assert set(declared_aliases) - set(callable_aliases) == set()
    # EMPTY SETS NOW, because the registry is empty. These said {"method"}
    # and {"autoapi"}: every alias was a rendered method borrowing a base
    # class's text. Kept rather than deleted, so that if an alias is ever
    # added again it is still held to being exactly that.
    assert {
        by_symbol[alias].category for alias in callable_aliases
    } <= {"method"}
    assert {
        by_symbol[alias].exposure for alias in callable_aliases
    } <= {"autoapi"}

    alias_debt = {
        alias: _missing_required_parameters(by_symbol[alias])
        for alias in callable_aliases
        if _missing_required_parameters(by_symbol[alias])
    }
    canonical_debt = {
        canonical: _missing_required_parameters(by_symbol[canonical])
        for canonical in set(callable_aliases.values())
        if _missing_required_parameters(by_symbol[canonical])
    }
    # 90 -> 0 over 2026-09-04. An alias inherits its base class's parameter
    # documentation as well as its prose, so most of these were drop-handler
    # methods carrying the base's debt rather than any of their own. Every
    # override documents its own parameters now, and the registry is empty,
    # so there is no borrowing left to owe anything.
    assert len(alias_debt) == 0
    assert sum(map(len, alias_debt.values())) == 0
    assert len(canonical_debt) == 0
    assert sum(map(len, canonical_debt.values())) == 0

    raw = _required_parameter_omission_inventory(items)
    deduplicated = _required_parameter_omission_inventory(
        items, callable_aliases,
    )
    # The gap IS the alias debt, so it fell with it: 140 -> 7.
    # The gap IS the alias debt, and the registry is empty, so there is none.
    assert len(raw[0]) - len(deduplicated[0]) == 0
    assert raw[1] - deduplicated[1] == {}
    assert raw[2] - deduplicated[2] == {}


def test_no_new_undocumented_required_public_parameters():
    """Hold the reverse-direction debt at zero.

    Every required parameter of every public callable (source-derived
    denominator, exact generated-field rule, validated rendered aliases) is
    named by a ``:param:`` field. Count, category buckets and digest are all
    exact, so a single new undocumented required parameter turns this red.
    """
    items = list(_public_callables())
    callable_aliases = _validated_callable_api_doc_aliases(
        items,
        _documentation_public_docstrings(),
        _documentation_api_doc_aliases(),
    )
    omissions, omitted_callables, omitted_parameters = (
        _required_parameter_omission_inventory(items, callable_aliases)
    )

    # Reached 0 on 2026-09-25, when every remaining undocumented required
    # public parameter was documented (2,290 on 2026-09-23; 2,570 when this
    # ratchet started). It is a ratchet at zero now: document the parameter,
    # never move the pin.
    assert omissions == [], "\n  ".join(omissions)
    assert omitted_callables == {}
    assert omitted_parameters == {}
    # sha256 of the empty list, kept so the digest check stays in force.
    assert _sha256_lines(omissions) == (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )


def test_no_docstring_claims_a_default_the_signature_contradicts():
    """"Defaults to 0" beside ``param=1`` is worse than no docstring: it is
    believed.

    ``None`` defaults are EXEMPT, and that is not a loophole. ``None`` as a
    sentinel meaning "work it out" is used throughout this package, and the
    useful thing to document there is what it resolves TO --
    ``setup_logging(level=None)`` documenting ``SPACR_LOG_LEVEL``, or
    ``open_crop_source(src=None)`` documenting ``settings['src']``. Flagging
    those reports 14 false positives and no real ones, which is how a check
    gets switched off.
    """
    wrong = []
    for path, node, doc in _documented_functions():
        if "efaults to" not in doc:
            continue
        defaults = _declared_defaults(node)
        for name, body in PARAM_FIELD.findall(doc):
            claim = CLAIMED_DEFAULT.search(body)
            if not claim or name not in defaults:
                continue
            try:
                actual = ast.literal_eval(defaults[name])
            except (ValueError, SyntaxError):
                continue        # a computed default; nothing to compare
            if actual is None:
                continue        # sentinel, documented by what it resolves to
            claimed = claim.group(1).strip("'\"")
            if str(actual) != claimed and repr(actual).strip("'\"") != claimed:
                wrong.append(
                    f"{path.name}:{node.name}({name}) says {claimed!r}, "
                    f"signature has {actual!r}")
    assert not wrong, "\n  ".join(wrong)
