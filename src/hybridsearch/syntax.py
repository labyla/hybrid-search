"""Local Tree-sitter grammars for declaration boundaries and syntactic navigation."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from importlib import import_module

from tree_sitter import Language, Node, Parser

GRAMMARS = {
    suffix: grammar
    for grammar, suffixes in {
        "javascript": (".js", ".jsx", ".mjs", ".cjs"),
        "typescript": (".ts", ".mts", ".cts"),
        "tsx": (".tsx",),
        "go": (".go",),
        "java": (".java",),
        "kotlin": (".kt", ".kts"),
        "rust": (".rs",),
        "c": (".c", ".h"),
        "cpp": (".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx"),
        "c_sharp": (".cs",),
        "php": (".php",),
    }.items()
    for suffix in suffixes
}
_ROUTINES = {
    "function_definition",
    "function_declaration",
    "function_item",
    "method_declaration",
    "method_definition",
    "local_function_statement",
    "generator_function_declaration",
}
_TYPES = {
    "class_declaration",
    "interface_declaration",
    "enum_declaration",
    "record_declaration",
    "struct_declaration",
    "trait_declaration",
    "struct_item",
    "enum_item",
    "trait_item",
    "class_specifier",
    "struct_specifier",
    "type_spec",
    "type_alias_declaration",
    "type_item",
    "object_declaration",
}
_CALLS = {
    "call_expression",
    "function_call_expression",
    "member_call_expression",
    "scoped_call_expression",
    "nullsafe_member_call_expression",
    "invocation_expression",
    "method_invocation",
    "new_expression",
    "object_creation_expression",
}
_IDENTIFIERS = {"identifier", "property_identifier", "field_identifier", "name", "type_identifier", "simple_identifier"}


@lru_cache(maxsize=len(GRAMMARS))
def _language(grammar: str) -> Language:
    package = "typescript" if grammar == "tsx" else grammar
    module = import_module("tree_sitter_" + package)
    factory = "language_" + grammar if grammar in {"php", "typescript", "tsx"} else "language"
    return Language(getattr(module, factory)())


@dataclass
class Structure:
    starts: set[int] = field(default_factory=set)
    definitions: list[tuple[str, int]] = field(default_factory=list)
    calls: list[tuple[str, int]] = field(default_factory=list)
    imports: dict[str, tuple[str, str]] = field(default_factory=dict)
    spans: list[tuple[int, int]] = field(default_factory=list)


def _text(node: Node) -> str:
    return node.text.decode("utf-8")


def _name(node: Node | None) -> Node | None:
    """Follow only fields identifying the callee, never identifiers in arguments."""
    while node is not None and node.type not in _IDENTIFIERS:
        if node.type in {"navigation_expression", "qualified_name", "scoped_identifier", "qualified_identifier"}:
            node = node.named_children[-1] if node.named_child_count else None
        else:
            node = next(
                (
                    v
                    for key in ("declarator", "name", "property", "field", "function")
                    if (v := node.child_by_field_name(key)) is not None
                ),
                None,
            )
    return node


def _import(node: Node, out: Structure) -> None:
    source = node.child_by_field_name("source")
    if not source or source.type != "string" or node.has_error:
        return
    module = _text(source)[1:-1]
    for clause in node.named_children:
        if clause.type != "import_clause":
            continue
        for group in clause.named_children:
            if group.type != "named_imports":
                continue
            for spec in group.named_children:
                name = spec.child_by_field_name("name")
                if name:
                    alias = spec.child_by_field_name("alias") or name
                    out.imports[_text(alias)] = (module, _text(name))


def parse_source(text: str, suffix: str) -> Structure:
    grammar = GRAMMARS[suffix.lower()]
    root = Parser(_language(grammar)).parse(text.encode("utf-8")).root_node
    result = Structure()
    stack = [root]
    while stack:
        node = stack.pop()
        if node.is_error or node.is_missing:
            continue
        stack.extend(reversed(node.named_children))
        kind = node.type
        if kind == "import_statement":
            _import(node, result)
            continue
        if kind in _CALLS:
            target = (
                node.child_by_field_name("function")
                or node.child_by_field_name("name")
                or node.child_by_field_name("constructor")
                or node.child_by_field_name("type")
            )
            if target is None and grammar == "kotlin":
                target = node.named_child(0)
            name = _name(target)
            if name and not name.is_missing:
                result.calls.append((_text(name), name.start_point.row + 1))
            continue
        binding = kind == "variable_declarator" and grammar in {"javascript", "typescript", "tsx"}
        if not (binding or kind in _ROUTINES or kind in _TYPES):
            continue
        name = _name(node.child_by_field_name("name") or node.child_by_field_name("declarator"))
        if not name or name.is_missing or not node.child_count:
            continue
        result.definitions.append((_text(name), name.start_point.row + 1))
        boundary = node
        if binding:
            if not node.parent or node.parent.type not in {"lexical_declaration", "variable_declaration"}:
                continue
            boundary = node.parent
        if boundary.parent and boundary.parent.type == "export_statement":
            boundary = boundary.parent
        result.starts.add(boundary.start_point.row)
        if kind in _ROUTINES or binding:
            result.spans.append((boundary.start_point.row + 1, boundary.end_point.row + 1))
    return result
