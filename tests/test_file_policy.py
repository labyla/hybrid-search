import pytest

from hybridsearch import HybridSearch
from hybridsearch.scanner import scan_paths

from .test_project_index import write_source
from .test_read_only_missing import FakeEmbeddingProvider


def test_file_policy_is_shared_by_explicit_paths_and_directory_scan(tmp_path):
    root = tmp_path / "project"
    internal = write_source(root / "doc" / "inside.txt", "Visible paragraph.")
    external = write_source(tmp_path / "unrelated" / "outside.txt", "Other project.")
    alias = root / "doc" / "alias.txt"
    alias.symlink_to(internal)
    escaped = root / "doc" / "outside.txt"
    escaped.symlink_to(external)
    (root / "linked-directory").symlink_to(external.parent, target_is_directory=True)
    protected = (
        write_source(root / ".git" / "note.txt", "Git internals."),
        write_source(root / ".hybridsearch" / "note.txt", "Index internals."),
        write_source(root / "doc" / "credentials.txt", "Secret file."),
        write_source(root / "doc" / "generated.txt", "Generated text."),
    )
    rules = {
        "allowed_roots": (root,),
        "extensions": (".txt",),
        "include": ("doc/*.txt",),
        "exclude": ("generated.txt",),
    }
    directory = scan_paths([root], **rules)
    selection = scan_paths([internal, alias, escaped, *protected], **rules)
    assert [entry.path for entry in directory.files] == [internal]
    assert [entry.path for entry in selection.files] == [internal]
    assert directory.cleanup_roots == (root,)


@pytest.mark.asyncio
async def test_two_roots_custom_extension_binary_skip_and_plain_text_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(HybridSearch, "_model", lambda self: (FakeEmbeddingProvider(), "model-digest"))
    first = tmp_path / "left"
    second = tmp_path / "right"
    source = write_source(first / "guide.log", "Plain header\nNeedle context.\n\nNext page.")
    (first / "binary.log").write_bytes(b"visible term\0\x01\x02")
    custom_storage = tmp_path / "persistent"
    write_source(custom_storage / "derived.log", "Needle should never be indexed.")
    write_source(second / "notes.txt", "Readable text in a second root.")
    write_source(tmp_path / ".hybridsearch.toml", '[indexing]\nextensions = [".log", ".txt"]\n')
    engine = HybridSearch(tmp_path, index_path=custom_storage, roots=[first, second, custom_storage])
    assert (await engine.index()).indexed_chunks == 2
    assert engine.stats().indexed_sources == 2
    (hit,) = await engine.search("needle", mode="bm25")
    assert hit["source"] == str(source)
    assert hit["heading"] == "" and hit["start_line"] == 1 and hit["end_line"] == 4
    assert engine.expand(hit["chunk_hash"]).content == source.read_text()
