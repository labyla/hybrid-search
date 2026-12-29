"""Settings for local file search."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from .embeddings.onnx import PROFILES

DEFAULT_EXTENSIONS = (".md", ".markdown", ".txt")


@dataclass(frozen=True)
class Settings:
    project_dir: Path
    index_path: Path
    model_dir: Path | None
    model_file: str
    model_id: str
    batch_size: int
    roots: tuple[Path, ...]
    extensions: tuple[str, ...]
    include: tuple[str, ...]
    exclude: tuple[str, ...]
    ignore_files: tuple[str, ...]
    max_chunk_size: int
    overlap_lines: int
    python_ast: bool = False
    cross_file_batches: bool = False
    tree_sitter: bool = False
    profile: str = "bge-m3"
    token_budget: int = 1536


def local_path(value: str | Path, relative_to: Path) -> Path:
    if not isinstance(value, (str, Path)) or not str(value):
        raise ValueError("A local path must be a non-empty string.")
    if "://" in str(value) or str(value).startswith("unix:"):
        raise ValueError(f"Expected a local path, got {value!r}.")
    return (relative_to / Path(value).expanduser()).resolve()


def _read(path: Path) -> dict:
    try:
        with path.open("rb") as stream:
            config = tomllib.load(stream)
    except FileNotFoundError:
        return {}
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    for section in ("index", "indexing", "embedding", "chunking"):
        if section in config and not isinstance(config[section], dict):
            raise ValueError(f"{path}: [{section}] must be a table.")
    return config


def _strings(section: dict, key: str, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    values = section.get(key, list(default))
    if not isinstance(values, list) or not all(isinstance(value, str) and value for value in values):
        raise ValueError(f"{key} must be an array of non-empty strings.")
    return tuple(values)


def _integer(section: dict, key: str, default: int, minimum: int) -> int:
    value = section.get(key, default)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} must be an integer greater than or equal to {minimum}.")
    return value


def settings_for(
    project_dir: str | Path | None = None,
    *,
    index_path: str | Path | None = None,
    model_dir: str | Path | None = None,
    roots: list[str | Path] | tuple[str | Path, ...] | None = None,
) -> Settings:
    if project_dir is None:
        cwd = Path.cwd().resolve()
        project = next(
            (
                path
                for path in (cwd, *cwd.parents)
                if (path / ".hybridsearch.toml").is_file() or (path / ".git").exists()
            ),
            cwd,
        )
    else:
        project = local_path(project_dir, Path.cwd())
    if not project.is_dir():
        raise ValueError(f"Project directory does not exist: {project}")
    global_config = _read(Path.home() / ".config" / "hybridsearch" / "config.toml")
    project_config = _read(project / ".hybridsearch.toml")
    config = {
        key: {**global_config.get(key, {}), **project_config.get(key, {})}
        for key in ("index", "indexing", "embedding", "chunking")
    }
    embedding = config["embedding"]
    indexing = config["indexing"]
    chunking = config["chunking"]
    model = model_dir or os.environ.get("HYBRIDSEARCH_MODEL_DIR") or embedding.get("model_dir")
    index = (
        index_path or os.environ.get("HYBRIDSEARCH_INDEX_PATH") or config["index"].get("path", ".hybridsearch/index")
    )
    profile = embedding.get("profile", "bge-m3")
    if not isinstance(profile, str) or profile not in PROFILES:
        raise ValueError("embedding.profile must be bge-m3, jina-code or e5-small.")
    model_id = embedding.get("model_id", PROFILES[profile])
    model_file = embedding.get("model_file", "model_quantized.onnx")
    if not all(isinstance(value, str) and value for value in (model_id, model_file)):
        raise ValueError("embedding.model_id and embedding.model_file must be non-empty strings.")
    if Path(model_file).name != model_file or not model_file.endswith(".onnx"):
        raise ValueError("embedding.model_file must be an ONNX filename inside embedding.model_dir.")
    configured_roots = roots if roots is not None else _strings(indexing, "roots", (".",))
    if not configured_roots:
        raise ValueError("At least one indexing root is required.")
    extensions = _strings(indexing, "extensions", DEFAULT_EXTENSIONS)
    for flag in ("python_ast", "tree_sitter"):
        if not isinstance(chunking.get(flag, False), bool):
            raise ValueError(f"{flag} must be a boolean.")
    if not isinstance(embedding.get("cross_file_batches", False), bool):
        raise ValueError("cross_file_batches must be a boolean.")
    return Settings(
        cross_file_batches=embedding.get("cross_file_batches", False),
        tree_sitter=chunking.get("tree_sitter", False),
        python_ast=chunking.get("python_ast", False),
        project_dir=project,
        index_path=local_path(index, project),
        model_dir=local_path(model, project) if model else None,
        model_file=model_file,
        model_id=model_id,
        profile=profile,
        token_budget=_integer(embedding, "token_budget", 1536, 1),
        batch_size=_integer(embedding, "batch_size", 32, 1),
        roots=tuple(dict.fromkeys(local_path(root, project) for root in configured_roots)),
        extensions=tuple(dict.fromkeys("." + extension.lower().lstrip(".") for extension in extensions)),
        include=_strings(indexing, "include"),
        exclude=_strings(indexing, "exclude"),
        ignore_files=_strings(indexing, "ignore_files"),
        max_chunk_size=_integer(chunking, "max_chunk_size", 1500, 1),
        overlap_lines=_integer(chunking, "overlap_lines", 2, 0),
    )
