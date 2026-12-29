"""Optional session-local source navigation. Never import or execute project code."""

from __future__ import annotations

import ast
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .adaptive import compact, select_size
from .graph import JS_EXTENSIONS, js_module, python_module, resolve
from .io import BinarySourceError, read_source
from .navigation_cache import navigation_cache
from .scanner import source_in_scope
from .store import MilvusStore, SearchHit
from .strategy import Functions
from .syntax import GRAMMARS, parse_source

if TYPE_CHECKING:
    from .config import Settings

_JS = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")
_DECL = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class|const|let|var|interface|type)\s+([\w$]+)"
)
_IMPORT = re.compile(r"""import\s*\{([^}]+)\}\s*from\s*['"]([^'"]+)['"]""")
_TEST = re.compile(r"(?:^|[/_.-])(?:tests?|spec|__tests__)(?:[/_.-]|$)", re.I)
_USAGE = re.compile(r"\b(?:calls?|called|caller|uses?|used|usage|references?|вызыва\w*|использу\w*|вызов\w*)\b", re.I)
_TEST_INTENT = re.compile(r"\b(?:tests?|tested|testing|specs?|тест\w*)\b", re.I)


_STOP = {
    "the",
    "and",
    "that",
    "this",
    "where",
    "what",
    "when",
    "how",
    "why",
    "does",
    "are",
    "for",
    "with",
    "from",
    "into",
    "its",
    "can",
    "used",
    "using",
    "called",
    "find",
    "show",
    "definition",
    "implementation",
    "где",
    "как",
    "что",
    "для",
    "или",
    "при",
    "вызов",
    "определение",
}


def _terms(text: str) -> set[str]:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    words = re.findall(r"[^\W_]+", text.lower())
    return {w[:-1] if len(w) > 4 and w.endswith("s") else w for w in words if len(w) > 2 and w not in _STOP}


@dataclass(frozen=True)
class Site:
    source: str
    line: int
    name: str

    def inside(self, hit: SearchHit) -> bool:
        return (
            self.source == hit["source"]
            and hit["start_line"] <= self.line <= hit["end_line"]
            and self.name in hit["content"]
        )


def _python(text: str, spans: list[tuple[int, int]], tree=None):
    tree = tree or ast.parse(text)
    defs = []
    calls = []
    imports = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            defs.append((node.name, node.lineno))
            if not isinstance(node, ast.ClassDef):
                spans.append((node.lineno, node.end_lineno or node.lineno))
        elif isinstance(node, ast.Assign):
            defs.extend(
                (target.id, node.lineno)
                for target in node.targets
                if isinstance(target, ast.Name) and target.id.isupper()
            )
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imports[alias.asname or alias.name] = ("." * node.level + (node.module or ""), alias.name)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            calls.append((node.func.id, node.lineno))
    return defs, calls, imports


def _javascript(text: str):
    defs = []
    calls = []
    imports = {}
    for block, module in _IMPORT.findall(text):
        for part in block.split(","):
            names = re.split(r"\s+as\s+", part.strip())
            if names[0]:
                imports[names[-1]] = (module, names[0])
    for n, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith(("//", "/*", "*")):
            continue
        decl = _DECL.match(line)
        if decl:
            defs.append((decl[1], n))
        calls.extend(
            (match[1], n)
            for match in re.finditer(r"(?<![.\w$])([a-zA-Z_$][\w$]*)\s*\(", line)
            if not decl or match.start(1) != decl.start(1)
        )
    return defs, calls, imports


def _module_matches(caller: Path, module: str, target: Path) -> bool:
    if caller.suffix == ".py":
        if target.suffix != ".py":
            return False
        level = len(module) - len(module.lstrip("."))
        name = module[level:].replace(".", "/")
        stem = target.parent if target.name == "__init__.py" else target.with_suffix("")
        if not level:
            return str(stem).endswith("/" + name)
        return level <= len(caller.parents) and caller.parents[level - 1] / name == stem
    if not module.startswith(".") or target.suffix not in _JS:
        return False
    expected = Path(os.path.normpath(caller.parent / module))
    return (
        target == expected
        or target.with_suffix("") == expected
        or (target.stem == "index" and target.parent == expected)
    )


class CodeIndex:
    """Map declarations and direct calls onto existing indexed hits for one locked session."""

    def __init__(
        self,
        settings: Settings,
        hashes: dict[str, str],
        *,
        graph: bool = False,
        persistent: bool = False,
        functions: bool = False,
    ):
        self.functions = Functions() if functions else None
        with navigation_cache(settings, persistent) as cache:
            self._build(settings, hashes, graph, cache)
            self.reused_files = cache.hits if cache else 0
            self.reused_links = cache.reused if cache else 0
            self.parsed_files = cache.written if cache else 0

    def _build(self, settings, hashes, graph, cache):
        self.graph = graph
        self.owners = {}
        modules = {}
        self.tree_sitter = settings.tree_sitter
        self.defs: dict[str, list[Site]] = defaultdict(list)
        self.calls: dict[str, list[Site]] = defaultdict(list)
        self.edges: dict[str, list[tuple[Site, Site]]] = defaultdict(list)
        self.spans = defaultdict(list)
        self.reverse = defaultdict(list)
        self.by_name = defaultdict(list)
        self.local_owners = {}
        imports_by_source = {}
        protected = (settings.index_path,) + ((settings.model_dir,) if settings.model_dir else ())
        for source, digest in sorted(hashes.items()):
            path = Path(source)
            structural = self.tree_sitter and path.suffix.lower() in GRAMMARS
            if (
                (not structural and path.suffix not in (".py", *_JS))
                or ".." in path.parts
                or not source_in_scope(path, settings.roots, protected)
            ):
                continue
            try:
                text, actual = read_source(path)
                if actual != digest:
                    continue
                saved = cache.get(source, digest, graph) if cache else None
                if saved:
                    defs, calls, imports, self.spans[source], module = saved
                    if graph and module:
                        modules[source] = module
                else:
                    if graph and path.suffix.lower() in JS_EXTENSIONS:
                        modules[source] = js_module(text, path.suffix.lower())
                    if structural:
                        parsed = parse_source(text, path.suffix)
                        defs, calls, imports = parsed.definitions, parsed.calls, parsed.imports
                        self.spans[source] = parsed.spans
                    elif path.suffix == ".py":
                        tree = ast.parse(text)
                        if graph:
                            modules[source] = python_module(tree)
                        defs, calls, imports = _python(text, self.spans[source], tree)
                    else:
                        defs, calls, imports = _javascript(text)
                    if cache:
                        cache.put(source, digest, graph, defs, calls, imports, self.spans[source], modules.get(source))
            except (OSError, BinarySourceError, SyntaxError, ValueError, RecursionError):
                continue
            if self.functions is not None:
                self.functions.add(path, text, self.spans[source])
            imports_by_source[source] = imports
            starts = {line: name for name, line in defs}
            self.local_owners[source] = sorted(
                (end - start, start, end, starts[start]) for start, end in self.spans[source] if start in starts
            )
            for name, line in defs:
                self.defs[name].append(Site(source, line, name))
            for name, line in calls:
                self.calls[imports.get(name, ("", name))[1]].append(Site(source, line, name))
        if cache:
            cache.prune(imports_by_source)
        resolved = set()
        if graph:
            for src, alias, line, dest, target_name, target_line, owner in (
                cache.resolve(modules, hashes) if cache else resolve(modules)
            ):
                target = Site(dest, target_line, target_name)
                if target not in self.defs[target_name]:
                    self.defs[target_name].append(target)
                call = Site(src, line, alias)
                resolved.add(call)
                pair = (call, target)
                self.owners[pair] = owner
                self.edges[src].append(pair)
                self.reverse[dest].append(pair)
                self.by_name[target.name].append(pair)
                if call not in self.calls[target.name]:
                    self.calls[target.name].append(call)
                if alias != target.name:
                    self.by_name[alias].append(pair)
                    if call not in self.calls[alias]:
                        self.calls[alias].append(call)
        for name, sites in self.calls.items():
            for site in sites:
                module = imports_by_source[site.source].get(site.name, ("", name))[0]
                if graph and (site in resolved or module):
                    continue
                options = [
                    d
                    for d in self.defs.get(name, ())
                    if (
                        _module_matches(Path(site.source), module, Path(d.source))
                        if module
                        else d.source == site.source
                    )
                ]
                if len(options) == 1:
                    pair = (site, options[0])
                    self.edges[site.source].append(pair)
                    self.reverse[options[0].source].append(pair)
                    self.by_name[name].append(pair)

    def _use_neighbors(self, site: Site, python_ast: bool) -> bool:
        return python_ast if site.source.endswith(".py") else self.tree_sitter

    def _near(self, site: Site, hit: SearchHit) -> bool:
        if site.source != hit["source"] or not (site.source.endswith(".py") or self.tree_sitter):
            return False
        start, end = hit["start_line"], hit["end_line"]
        if start - 12 <= site.line <= end + 12:
            return True
        return any(a <= site.line <= b and a <= end and b >= start for a, b in self.spans[site.source])

    def _best_pair(self, query, hits, names, neighbors, caller_context=False):
        """Compare evidence at both ends of a resolved edge, with a confidence floor."""
        query_terms = _terms(query)
        candidates = {}
        for hit in hits:
            for pair in self.edges.get(hit["source"], ()):
                candidates[pair] = None
            for pair in self.reverse.get(hit["source"], ()):
                candidates[pair] = None
        for name in names:
            for pair in self.by_name.get(name, ()):
                candidates[pair] = None

        def evidence(site):
            result = 0
            for rank, hit in enumerate(hits, 1):
                if site.inside(hit):
                    return 1 + 1 / rank
                if self._use_neighbors(site, neighbors) and self._near(site, hit):
                    result = max(result, 0.5 / rank)
            return result

        best = None
        high = 0
        for call, target in candidates:
            owner = self.owners.get((call, target), "")
            if caller_context and not owner:
                owner = next(
                    (
                        name
                        for _, start, end, name in self.local_owners.get(call.source, ())
                        if start <= call.line <= end
                    ),
                    "",
                )
            exact = target.name in names or (self.graph and call.name in names)
            named_caller = bool(owner and owner in names)
            if names and not exact and not named_caller:
                continue
            left, right = evidence(call), evidence(target)
            overlap = len(_terms(target.name) & query_terms)
            if not exact and not named_caller and (not (left or right) or not overlap):
                continue
            score = 4 * exact + 2 * overlap + left + right
            if (call, target) in self.owners:
                # Distinguish same-name imports using caller and module evidence.
                context = _terms(owner) | _terms(Path(call.source).stem) | _terms(Path(target.source).stem)
                score += 3 * named_caller + 1.5 * len(context & query_terms)
            if caller_context and owner:
                score += 5 * named_caller + 2 * len((_terms(owner) - _terms(target.name)) & query_terms)
            if score > high:
                high = score
                best = (call, target)
        return best

    def rank(
        self,
        store: MilvusStore,
        query: str,
        hits: list[SearchHit],
        limit: int,
        *,
        symbols: bool,
        links: bool,
        rank_pairs: bool = False,
        neighbors: bool = False,
        caller_context: bool = False,
        adaptive: bool = False,
    ) -> list[SearchHit]:
        words = re.findall(r"[\w$]+", query)
        names = [
            w
            for w in words
            if (w in self.defs or (self.graph and w in self.by_name))
            and (
                len(words) == 1
                or w
                not in {
                    "get",
                    "set",
                    "use",
                    "test",
                    "call",
                    "is",
                    "a",
                    "in",
                    "on",
                    "of",
                    "as",
                    "to",
                    "from",
                    "for",
                    "and",
                }
            )
        ]
        names.sort(key=lambda word: "_" not in word and word.islower())
        test = bool(_TEST_INTENT.search(query))
        usage = bool(_USAGE.search(query))
        if (
            rank_pairs
            and len(words) > 1
            and not (
                test
                or usage
                or re.search(r"\b(?:definition|defined|declare\w*|определен\w*|объявлен\w*)\b", query, re.I)
            )
        ):
            names = [n for n in names if "_" in n or not n.islower() or f"`{n}`" in query]
        selected: list[SearchHit] = []
        paired = False

        def promote(site: Site):
            hit = next((h for h in hits if site.inside(h)), None)
            if hit is None:
                hit = next((h for h in store.at_line(site.source, site.line) if site.inside(h)), None)
            if hit and all(h["chunk_hash"] != hit["chunk_hash"] for h in selected):
                selected.append({**hit, "score": 1.0})
            return hit is not None

        def priority(site: Site):
            return next((i for i, h in enumerate(hits) if site.inside(h)), len(hits))

        if symbols:
            for name in names:
                if test:
                    sites = self.defs.get("test_" + name, []) or [
                        s for s in self.calls.get(name, []) if _TEST.search(s.source)
                    ]
                elif usage:
                    sites = self.calls.get(name, [])
                else:
                    sites = self.defs.get(name, []) or [t for _, t in self.by_name.get(name, ())]
                if sites:
                    promote(min(sites, key=priority))
                    break

        if (
            rank_pairs
            and limit > 1
            and not test
            and (
                usage
                or not names
                or not selected
                or re.search(r"\b(?:defined|definition|implementation|определен\w*)\b", query, re.I)
            )
        ):
            pair = self._best_pair(query, [*selected, *hits], names, neighbors, caller_context)
            if pair:
                previous = selected.copy()
                selected.clear()
                if all(promote(site) for site in pair):
                    paired = True
                    selected.extend(h for h in previous if h not in selected)
                else:
                    selected[:] = previous
        elif not rank_pairs and links and limit > 1 and not test and (usage or not names or not selected):
            # Prefer the named relation, otherwise follow a direct call in the best passages.
            for hit in [*selected, *(hits if names else hits[:3])]:
                pairs = [
                    (call, target)
                    for call, target in self.edges.get(hit["source"], [])
                    if (call.inside(hit) or (self._use_neighbors(call, neighbors) and self._near(call, hit)))
                    and (target.name in names if names else True)
                ]
                if not pairs:
                    continue
                call, target = max(
                    pairs,
                    key=lambda pair: len(
                        set(re.findall(r"[a-z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", pair[1].name).lower()))
                        & set(query.lower().split())
                    ),
                )
                if promote(call) and promote(target):
                    paired = True
                    break
        ids = {h["chunk_hash"] for h in selected}
        ranked = selected + [h for h in hits if h["chunk_hash"] not in ids]
        if adaptive:
            size = select_size(query, limit, selected, names, self.defs, usage, test, paired)
            return compact(ranked, size)
        return ranked[:limit]
