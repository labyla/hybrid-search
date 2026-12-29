"""Markdown chunking — split markdown files into semantic chunks by headings."""

from __future__ import annotations

import hashlib
import itertools
import re
from dataclasses import dataclass, field

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)

# Minimum meaningful text length after stripping metadata noise.
# Chunks with less useful text than this are dropped during chunking.
_MIN_MEANINGFUL_LEN = 2
MARKDOWN_EXTENSIONS = (".md", ".markdown")


def clean_content_for_embedding(text: str) -> str:
    """Strip metadata noise from chunk content before embedding.

    Removes HTML comments (<!-- ... -->), which often contain session/turn
    UUIDs and transcript paths that dilute embedding quality.  The original
    content stored in Milvus is unchanged — this only affects the text
    sent to the embedding model.
    """
    cleaned = _HTML_COMMENT_RE.sub("", text)
    # Collapse runs of blank lines left behind by removed comments
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _has_meaningful_content(text: str) -> bool:
    """Return True if *text* has enough substance to be worth indexing.

    Strips HTML comments, heading lines, and whitespace, then checks
    whether the remaining body text meets the minimum length threshold.
    A section like ``## Session 03:16`` with no body is rejected, while
    ``## Title\\nSome real content`` is kept.
    """
    # Remove HTML comments first
    stripped = _HTML_COMMENT_RE.sub("", text)
    # Remove heading lines — we only care about body text
    lines = [ln for ln in stripped.splitlines() if not _HEADING_RE.match(ln)]
    body = "\n".join(lines).strip()
    return len(body) >= _MIN_MEANINGFUL_LEN


@dataclass(frozen=True)
class Chunk:
    """A single chunk extracted from a markdown document."""

    content: str
    source: str  # file path
    heading: str  # nearest heading (empty string for preamble)
    heading_level: int  # 0 for preamble
    start_line: int
    end_line: int
    content_hash: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        if not self.content_hash:
            h = hashlib.sha256(self.content.encode()).hexdigest()[:16]
            object.__setattr__(self, "content_hash", h)


def compute_chunk_id(
    source: str,
    start_line: int,
    end_line: int,
    content_hash: str,
    model: str,
) -> str:
    """Compute a composite chunk ID in the original MemSearch format.

    ``hash(source:path:startLine:endLine:contentHash:model)``
    """
    raw = f"markdown:{source}:{start_line}:{end_line}:{content_hash}:{model}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def chunk_markdown(
    text: str,
    source: str = "",
    *,
    max_chunk_size: int = 1500,
    overlap_lines: int = 2,
) -> list[Chunk]:
    """Split markdown *text* into chunks, breaking on headings.

    Chunks that exceed *max_chunk_size* characters are split further at
    paragraph boundaries.  A small *overlap_lines* context is carried
    forward to preserve continuity.
    """
    lines = text.split("\n")
    # Find all heading positions
    heading_positions: list[tuple[int, int, str]] = []  # (line_idx, level, title)
    for i, line in enumerate(lines):
        m = _HEADING_RE.match(line)
        if m:
            heading_positions.append((i, len(m.group(1)), m.group(2).strip()))

    # Build sections between headings
    sections: list[tuple[int, int, str, int]] = []  # (start, end, heading, level)
    if not heading_positions or heading_positions[0][0] > 0:
        end = heading_positions[0][0] if heading_positions else len(lines)
        sections.append((0, end, "", 0))

    for idx, (line_idx, level, title) in enumerate(heading_positions):
        next_start = heading_positions[idx + 1][0] if idx + 1 < len(heading_positions) else len(lines)
        sections.append((line_idx, next_start, title, level))

    chunks: list[Chunk] = []
    for start, end, heading, level in sections:
        section_text = "\n".join(lines[start:end]).strip()
        if not section_text or not _has_meaningful_content(section_text):
            continue

        if len(section_text) <= max_chunk_size:
            chunks.append(
                Chunk(
                    content=section_text,
                    source=source,
                    heading=heading,
                    heading_level=level,
                    start_line=start + 1,
                    end_line=end,
                )
            )
        else:
            # Split large sections at paragraph boundaries
            chunks.extend(
                _split_large_section(
                    lines[start:end],
                    source=source,
                    heading=heading,
                    heading_level=level,
                    base_line=start,
                    max_size=max_chunk_size,
                    overlap=overlap_lines,
                )
            )

    return chunks


def chunk_text(text: str, source: str = "", *, max_chunk_size: int = 1500, overlap_lines: int = 2) -> list[Chunk]:
    """Split plain text on paragraph and line boundaries while retaining line ranges."""
    lines = text.split("\n")
    content = text.strip()
    if not content:
        return []
    if len(content) <= max_chunk_size:
        return [Chunk(content, source, "", 0, 1, len(lines))]
    return _split_large_section(
        lines,
        source=source,
        heading="",
        heading_level=0,
        base_line=0,
        max_size=max_chunk_size,
        overlap=overlap_lines,
        markdown=False,
    )


def _split_large_section(
    lines: list[str],
    *,
    source: str,
    heading: str,
    heading_level: int,
    base_line: int,
    max_size: int,
    overlap: int,
    markdown: bool = True,
) -> list[Chunk]:
    """Split a large section into smaller chunks.

    Split priority: paragraph boundary > line boundary > sentence/char boundary.
    """
    chunks: list[Chunk] = []
    current_lines: list[str] = []
    current_start = 0

    def _emit(content: str, start_line: int, end_line: int) -> None:
        # A split part containing only comments would become an empty embedding
        # input. Keep non-empty fragments, including one-character remainders.
        if not markdown or clean_content_for_embedding(content):
            chunks.append(
                Chunk(
                    content=content,
                    source=source,
                    heading=heading,
                    heading_level=heading_level,
                    start_line=start_line,
                    end_line=end_line,
                )
            )

    def _emit_bounded(content: str, start_line: int, end_line: int) -> None:
        content = content.strip()
        if not content:
            return
        if len(content) > max_size:
            for part in _split_long_text(content, max_size):
                _emit(part.strip(), start_line, end_line)
        else:
            _emit(content, start_line, end_line)

    for i, line in enumerate(lines):
        current_lines.append(line)
        text = "\n".join(current_lines)

        is_paragraph_break = line.strip() == "" and i + 1 < len(lines)
        is_last_line = i == len(lines) - 1

        # Preferred: split at paragraph boundary
        if len(text) >= max_size and is_paragraph_break:
            _emit_bounded(text, base_line + current_start + 1, base_line + i + 1)
            overlap_start = max(0, len(current_lines) - overlap)
            current_lines = current_lines[overlap_start:]
            current_start = i + 1 - len(current_lines)
            continue

        # Forced line-boundary split: no paragraph break found but text is
        # too large.  Roll back the current line so the previous lines form
        # a chunk and the current line starts the next one.
        if len(text) >= max_size and not is_paragraph_break and len(current_lines) > 1:
            current_lines.pop()
            content = "\n".join(current_lines).strip()
            _emit_bounded(content, base_line + current_start + 1, base_line + i)
            # Overlap is a maximum. Carry only whole lines that fit alongside
            # the next line, otherwise splitting repeats and fragments old records.
            remaining = max_size - len(line)
            start = len(current_lines)
            while start > 0 and len(current_lines) - start < overlap:
                size = len(current_lines[start - 1]) + 1
                if size > remaining:
                    break
                remaining -= size
                start -= 1
            current_lines = [*current_lines[start:], line]
            current_start = i - len(current_lines) + 1
            if len(line) < max_size:
                continue

        # Emit a long line immediately, including after a rollback. A following
        # paragraph break must not become part of every fragment's range.
        if len(line) >= max_size and len(current_lines) == 1:
            _emit_bounded(line, base_line + i + 1, base_line + i + 1)
            current_lines = []
            current_start = i + 1
            continue

        if is_last_line:
            _emit_bounded(text, base_line + current_start + 1, base_line + i + 1)
            current_lines = []

    # Flush any remaining content (e.g. a rolled-back line from the last
    # iteration that never got a chance to be emitted).
    if current_lines:
        remaining = "\n".join(current_lines).strip()
        if remaining:
            end_line = base_line + len(lines)
            start_line = base_line + current_start + 1
            _emit_bounded(remaining, start_line, end_line)

    return chunks


def section_bounds(lines: list[str], start_line: int, heading_level: int) -> tuple[int, int]:
    """Return a Markdown section's bounds as offsets for slicing the source lines."""
    start = 0 if heading_level == 0 else start_line - 1
    for position in range(min(start, len(lines) - 1), -1, -1):
        match = _HEADING_RE.match(lines[position])
        if match and len(match.group(1)) <= heading_level:
            start = position
            break
    for position in range(start_line, len(lines)):
        match = _HEADING_RE.match(lines[position])
        if match and (heading_level == 0 or len(match.group(1)) <= heading_level):
            return start, position
    return start, len(lines)


# Sentence-ending punctuation for splitting long text without line breaks.
# CJK punctuation (fullwidth stop/exclaim/question/semicolon + ellipsis)
# always acts as a boundary. ASCII punctuation (.!?;) only counts when
# followed by whitespace, end-of-string, or a CJK character -- so
# `user@example.com`, `path/to/file.py`, `http://foo.bar`, and `v1.2.3`
# are not split mid-token.
_SENTENCE_END_RE = re.compile(
    r"(?:……|…|[。\uFF01\uFF1F\uFF1B]\s*|[.!?;](?=\s|$|[\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF])\s*)"
)


def _split_long_text(text: str, max_size: int) -> list[str]:
    """Split a long string that has no line breaks into pieces ≤ *max_size*.

    Prefers splitting at sentence boundaries; falls back to character position.
    """
    parts: list[str] = []
    while len(text) > max_size:
        # Look for the last sentence boundary within max_size
        best = -1
        for m in _SENTENCE_END_RE.finditer(text, 0, max_size):
            best = m.end()
        if best > 0:
            parts.append(text[:best])
            text = text[best:]
        else:
            # No sentence boundary found — hard split at max_size
            parts.append(text[:max_size])
            text = text[max_size:]
    if text:
        parts.append(text)
    return parts


def chunk_python(text: str, source: str, *, max_chunk_size: int, overlap_lines: int) -> list[Chunk]:
    """Keep declarations together, splitting long bodies with the ordinary size bound."""
    import ast

    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return chunk_text(text, source, max_chunk_size=max_chunk_size, overlap_lines=overlap_lines)
    starts: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            starts.add(min([node.lineno, *(d.lineno for d in node.decorator_list)]) - 1)
    return chunk_declarations(text, source, starts, max_chunk_size=max_chunk_size, overlap_lines=overlap_lines)


def chunk_declarations(
    text: str, source: str, starts: set[int], *, max_chunk_size: int, overlap_lines: int
) -> list[Chunk]:
    from dataclasses import replace

    if not starts:
        return chunk_text(text, source, max_chunk_size=max_chunk_size, overlap_lines=overlap_lines)
    lines = text.split("\n")
    bounds = sorted(starts | {0, len(lines)})
    cuts = [0]
    # Pack adjacent small declarations, never split one just to fill a previous chunk.
    size = 0
    for a, b in itertools.pairwise(bounds):
        length = sum(len(line) + 1 for line in lines[a:b])
        if size and size + length - 1 > max_chunk_size:
            cuts.append(a)
            size = 0
        size += length
    cuts.append(len(lines))
    chunks = []
    for start, end in itertools.pairwise(cuts):
        group = chunk_text(
            "\n".join(lines[start:end]), source, max_chunk_size=max_chunk_size, overlap_lines=overlap_lines
        )
        chunks.extend(
            replace(chunk, start_line=chunk.start_line + start, end_line=chunk.end_line + start) for chunk in group
        )
    return chunks
