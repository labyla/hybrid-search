"""Command line entry point for HybridSearch."""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import click

from .core import HybridSearch, RefreshError
from .project import IndexBusyError, IndexUnavailableError


@click.group()
@click.version_option(package_name="hybridsearch")
@click.option("--project", type=click.Path(path_type=Path))
@click.option("--index-path", type=click.Path(path_type=Path))
@click.option("--model-dir", type=click.Path(path_type=Path))
@click.pass_context
def cli(ctx, project, index_path, model_dir):
    """Index and search local text files."""
    ctx.obj = (project, index_path, model_dir)


def _engine(options):
    project, index_path, model_dir = options
    return HybridSearch(project, index_path=index_path, model_dir=model_dir)


@contextmanager
def _command(ctx):
    try:
        with _engine(ctx.obj) as engine:
            yield engine
    except RefreshError as exc:
        click.echo(str(exc), err=True)
        ctx.exit(3)
    except IndexUnavailableError as exc:
        click.echo(str(exc), err=True)
        ctx.exit(4)
    except IndexBusyError as exc:
        click.echo(str(exc), err=True)
        ctx.exit(5)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc


def _output(enabled, data, status="ok"):
    if enabled:
        payload = json.dumps({"schema_version": 1, "status": status, "data": data}, ensure_ascii=False, allow_nan=False)
        click.echo(payload.encode("utf-8"))


def _report(ctx, report, json_output):
    _output(json_output, asdict(report), report.status)
    if not json_output:
        click.echo(f"Indexed {report.indexed_chunks} chunks.")
    for failure in report.failed_files:
        click.echo(f"{failure.path}: {failure.error}", err=True)
    if report.failed_files:
        ctx.exit(3)


@cli.command()
@click.argument("paths", nargs=-1, type=click.Path(path_type=Path))
@click.option("--force", is_flag=True)
@click.option("--json", "json_output", is_flag=True)
@click.pass_context
def index(ctx, paths, force, json_output):
    """Index the selected files or configured roots."""
    selection = [path.expanduser().absolute() for path in paths] if paths else None
    with _command(ctx) as engine:
        report = asyncio.run(engine.index(selection, force=force))
    _report(ctx, report, json_output)


@cli.command()
@click.option("--json", "json_output", is_flag=True)
@click.pass_context
def status(ctx, json_output):
    """Check index compatibility and source changes without updating the index."""
    with _command(ctx) as engine:
        result = engine.status()
    _output(json_output, asdict(result), "partial" if result.state == "unknown" else "ok")
    if not json_output:
        click.echo(result.state)
        for group in ("added", "modified", "deleted", "unchanged"):
            for path in getattr(result, group):
                click.echo(f"{group}: {path}")
        if result.reason:
            click.echo(result.reason, err=True)
        for failure in result.failed_files:
            click.echo(f"{failure.path}: {failure.error}", err=True)
    if result.state == "unknown":
        ctx.exit(3)


@cli.command()
@click.argument("query")
@click.option("--mode", type=click.Choice(["hybrid", "dense", "bm25"]), default="hybrid", show_default=True)
@click.option("--refresh", is_flag=True, help="Update the index once before searching.")
@click.option("--top-k", type=click.IntRange(min=1), default=10)
@click.option("--json", "json_output", is_flag=True)
@click.pass_context
def search(ctx, query, mode, top_k, refresh, json_output):
    """Search indexed files."""
    with _command(ctx) as engine:
        results = asyncio.run(engine.search(query, mode=mode, top_k=top_k, refresh=refresh))
    _output(json_output, {"mode": mode, "hits": results})
    if not json_output:
        for hit in results:
            click.echo(f"{hit['source']}:{hit['start_line']}-{hit['end_line']}  {hit['score']:.4f}")
            click.echo(hit["content"])


@cli.command()
@click.option("--input", "source", type=click.File("rb"), required=True, help="JSON file or - for stdin.")
@click.option("--mode", type=click.Choice(["hybrid", "dense", "bm25"]), default="hybrid", show_default=True)
@click.option("--refresh", is_flag=True, help="Update the index once before searching.")
@click.option("--top-k", type=click.IntRange(min=1), default=10)
@click.option("--json", "json_output", is_flag=True, flag_value=True, default=True, help="Emit JSON (the default).")
@click.pass_context
def search_batch(ctx, source, mode, top_k, refresh, json_output):
    """Search for a JSON array of queries using one index connection."""
    try:
        queries = json.loads(source.read().decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise click.UsageError("Batch input must contain valid UTF-8 JSON.") from exc
    except OSError as exc:
        raise click.ClickException(str(exc)) from exc
    if not isinstance(queries, list) or not queries:
        raise click.UsageError("Batch input must be a non-empty JSON array of query strings.")
    for position, query in enumerate(queries, start=1):
        if not isinstance(query, str) or not query.strip():
            raise click.UsageError(f"Batch query {position} must be a non-empty string.")
        try:
            query.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise click.UsageError(f"Batch query {position} contains invalid Unicode.") from exc

    async def run(engine):
        async with engine.search_session(refresh=refresh) as session:
            return [{"query": query, "hits": await session.search(query, mode=mode, top_k=top_k)} for query in queries]

    with _command(ctx) as engine:
        results = asyncio.run(run(engine))
    _output(json_output, {"mode": mode, "results": results})


@cli.command()
@click.argument("chunk_hash")
@click.option("--context-lines", type=click.IntRange(min=0))
@click.option("--section", is_flag=True)
@click.option("--json", "json_output", is_flag=True)
@click.pass_context
def expand(ctx, chunk_hash, context_lines, section, json_output):
    """Read the selected fragment or surrounding lines from its source."""
    if section and context_lines is not None:
        raise click.UsageError("Choose either --context-lines or --section.")
    with _command(ctx) as engine:
        result = engine.expand(chunk_hash, context_lines=context_lines or 0, section=section)
    _output(json_output, asdict(result))
    if not json_output:
        click.echo(f"{result.source}:{result.start_line}-{result.end_line}")
        click.echo(result.content)


@cli.command()
@click.option("--json", "json_output", is_flag=True)
@click.pass_context
def stats(ctx, json_output):
    """Show the active index size and model identifier."""
    with _command(ctx) as engine:
        result = engine.stats()
    _output(json_output, asdict(result))
    if not json_output:
        click.echo(f"{result.indexed_chunks} chunks in {result.indexed_sources} files")
        click.echo(f"Model: {result.model_id}")


@cli.command()
@click.option("--json", "json_output", is_flag=True)
@click.pass_context
def rebuild(ctx, json_output):
    """Rebuild the index from all configured roots."""
    with _command(ctx) as engine:
        report = asyncio.run(engine.rebuild())
    _report(ctx, report, json_output)


@cli.command()
@click.option("--yes", is_flag=True)
@click.option("--json", "json_output", is_flag=True)
@click.pass_context
def reset(ctx, yes, json_output):
    """Clear the project's derived index."""
    if not yes:
        if json_output:
            raise click.UsageError("reset --json requires --yes.")
        click.confirm("Clear the index for this project?", abort=True)
    with _command(ctx) as engine:
        deleted = engine.reset()
    _output(json_output, {"deleted": deleted})
    if not json_output:
        click.echo("Index cleared." if deleted else "No index to clear.")
