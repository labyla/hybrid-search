"""Static import resolution over already verified indexed sources only."""

from __future__ import annotations

import ast
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from tree_sitter import Parser

from .syntax import GRAMMARS, _language, _text

JS_EXTENSIONS = {k for k, v in GRAMMARS.items() if v in {"javascript", "typescript", "tsx"}}


@dataclass
class Module:
    definitions: dict[str, list[tuple[str, int]]] = field(default_factory=lambda: defaultdict(list))
    exports: dict[str, tuple[str, str]] = field(default_factory=dict)
    calls: list[tuple[str, int, str, str, str]] = field(default_factory=list)


def _shadows(nodes):
    """Treat local assignments as ambiguous, without entering nested scopes."""
    stack = list(nodes)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node.name
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            yield node.id
        elif not isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            stack.extend(ast.iter_child_nodes(node))


def _bindings(nodes):
    bindings = {}
    for node in nodes:
        if isinstance(node, ast.Import):
            for entry in node.names:
                key = entry.asname or entry.name.split(".")[0]
                bindings[key] = (entry.name if entry.asname else key, "")
        elif isinstance(node, ast.ImportFrom):
            for entry in node.names:
                bindings[entry.asname or entry.name] = ("." * node.level + (node.module or ""), entry.name)
    return bindings


def _join(module, part):
    return module + ("" if not module or module.endswith(".") else ".") + part


def python_module(tree):
    module = Module()
    routines = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    for node in tree.body:
        if isinstance(node, routines):
            module.definitions[node.name].append((node.name, node.lineno))
    module.exports = _bindings(tree.body)
    for name in _shadows(tree.body):
        module.exports.pop(name, None)

    def visit(node, bindings, owner):
        if isinstance(node, routines):
            owner = node.name
            bindings = bindings.copy()
            if not isinstance(node, ast.ClassDef):
                for arg in (
                    *node.args.args,
                    *node.args.posonlyargs,
                    *node.args.kwonlyargs,
                    node.args.vararg,
                    node.args.kwarg,
                ):
                    if arg:
                        bindings.pop(arg.arg, None)
            bindings.update(_bindings(node.body))
            for name in _shadows(node.body):
                bindings.pop(name, None)
        if isinstance(node, ast.Call):
            func = node.func
            parts = []
            while isinstance(func, ast.Attribute):
                parts.append(func.attr)
                func = func.value
            if isinstance(func, ast.Name) and func.id in bindings:
                path, symbol = bindings[func.id]
                if parts:
                    if symbol:
                        path = _join(path, symbol)
                    for part in reversed(parts[1:]):
                        path = _join(path, part)
                    symbol = parts[0]
                if symbol:
                    module.calls.append(
                        (parts[0] if parts else func.id, node.func.end_lineno or node.lineno, path, symbol, owner)
                    )
        for child in ast.iter_child_nodes(node):
            visit(child, bindings, owner)

    visit(tree, module.exports, "")
    return module


def js_module(text, suffix):
    """Resolve relative ES modules, including namespace/default imports and named re-exports."""
    root = Parser(_language(GRAMMARS[suffix])).parse(text.encode()).root_node
    module = Module()
    bindings = {}
    local = {}
    for node in root.named_children:
        source = node.child_by_field_name("source")
        path = _text(source)[1:-1] if source else ""
        if node.type == "import_statement" and not node.has_error:
            for clause in node.named_children:
                if clause.type != "import_clause":
                    continue
                for item in clause.named_children:
                    if item.type == "namespace_import":
                        bindings[_text(item.named_children[-1])] = (path, "")
                    elif item.type == "identifier":
                        bindings[_text(item)] = (path, "default")
                    elif item.type == "named_imports":
                        for spec in item.named_children:
                            name = spec.child_by_field_name("name")
                            if name:
                                bindings[_text(spec.child_by_field_name("alias") or name)] = (path, _text(name))
        exported = node.type == "export_statement"
        decl = node.child_by_field_name("declaration") if exported else node
        if exported:
            for clause in node.named_children:
                if clause.type == "export_clause":
                    for spec in clause.named_children:
                        name = spec.child_by_field_name("name")
                        if name:
                            module.exports[_text(spec.child_by_field_name("alias") or name)] = (path, _text(name))
        if not decl:
            continue
        for item in decl.named_children if decl.type in ("lexical_declaration", "variable_declaration") else [decl]:
            name = item.child_by_field_name("name")
            if name:
                key = _text(name)
                local[key] = name.start_point.row + 1
                if exported:
                    public = "default" if any(c.type == "default" for c in node.children) else key
                    module.definitions[public].append((key, local[key]))
    for alias, (path, key) in list(module.exports.items()):
        if not path and key in local:
            module.definitions[alias].append((key, local[key]))
        elif not path and key in bindings:
            module.exports[alias] = bindings[key]
    stack = [(root, "", frozenset())]
    while stack:
        node, owner, shadowed = stack.pop()
        if node.is_error or node.is_missing:
            continue
        if node.type in ("function_declaration", "method_definition", "variable_declarator"):
            name = node.child_by_field_name("name")
            if name:
                owner = _text(name)
        params = node.child_by_field_name("parameters") or node.child_by_field_name("parameter")
        if params:
            args = [params]
            hidden = set()
            while args:
                arg = args.pop()
                if arg.type == "identifier":
                    hidden.add(_text(arg))
                args.extend(arg.named_children)
            shadowed = shadowed | hidden
        stack.extend((child, owner, shadowed) for child in node.named_children)
        if node.type not in ("call_expression", "new_expression"):
            continue
        func = node.child_by_field_name("function") or node.child_by_field_name("constructor")
        if not func:
            continue
        obj = func.child_by_field_name("object")
        member = func.child_by_field_name("property") if obj else func
        key = _text(obj or func)
        if key in shadowed:
            continue
        binding = bindings.get(key)
        if binding and member:
            path, symbol = binding
            if bool(obj) != bool(symbol):
                module.calls.append((_text(member), member.start_point.row + 1, path, symbol or _text(member), owner))
    return module


def resolve(modules, sources=None):
    """Yield only unambiguous edges. Ignore cycles and missing or stale modules."""
    lookup = defaultdict(set)
    for source in modules:
        path = Path(source)
        if path.suffix == ".py":
            stem = path.parent if path.name == "__init__.py" else path.with_suffix("")
            lookup[("relative", str(stem))].add(source)
            for i in range(1, len(stem.parts)):
                lookup[("absolute", ".".join(stem.parts[i:]))].add(source)
        else:
            lookup[("js", source)].add(source)
            lookup[("js", str(path.with_suffix("")))].add(source)
            if path.stem == "index":
                lookup[("js", str(path.parent))].add(source)

    def follow(source, path, symbol):
        visited = set()
        while path and (source, path, symbol) not in visited:
            visited.add((source, path, symbol))
            caller = Path(source)
            if caller.suffix == ".py":
                level = len(path) - len(path.lstrip("."))
                if level > len(caller.parents):
                    return None
                if level:
                    key = ("relative", str(caller.parents[level - 1] / path[level:].replace(".", "/")))
                else:
                    key = ("absolute", path)
            elif path.startswith(("./", "../")):
                key = ("js", os.path.normpath(caller.parent / path))
                if key not in lookup and path.endswith(".js"):
                    key = ("js", key[1][:-3])
            else:
                return None
            candidates = lookup.get(key, ())
            if len(candidates) != 1:
                return None
            source = next(iter(candidates))
            target = modules[source]
            lines = target.definitions.get(symbol, ())
            if lines:
                return (source, *lines[0]) if len(lines) == 1 else None
            path, symbol = target.exports.get(symbol, ("", ""))
        return None

    for source, module in modules.items():
        if sources is not None and source not in sources:
            continue
        for name, line, path, symbol, owner in module.calls:
            result = follow(source, path, symbol)
            if result and result[0] != source:
                yield source, name, line, *result, owner
