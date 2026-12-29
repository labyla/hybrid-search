"""Command line entry point for HybridSearch."""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import click

from . import daemon as runtime
from .core import HybridSearch, RefreshError, _validate_search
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


def _retrieval_options(command):
    command = click.option("--complete-pairs", is_flag=True, help="Recover the missing endpoint of a direct call.")(
        command
    )
    command = click.option("--functions", is_flag=True, help="Use a routine-level index for behavior questions.")(
        command
    )
    command = click.option("--auto", is_flag=True, help="Route hybrid queries by intent.")(command)
    command = click.option("--retry", is_flag=True, help="Try deeper dense search for weak descriptive results.")(
        command
    )
    command = click.option("--semantic", is_flag=True, help="Rerank descriptive hybrid queries by nearby concepts.")(
        command
    )
    command = click.option("--caller-context", is_flag=True, help="Use enclosing routines to rank pairs.")(command)
    command = click.option(
        "--adaptive", is_flag=True, help="Trim overlapping lines and reduce confident symbol results (hybrid)."
    )(command)
    command = click.option(
        "--graph", is_flag=True, help="Resolve cross-file Python and ES module calls (implies --rank-pairs)."
    )(command)
    command = click.option(
        "--symbols", is_flag=True, help="Prioritize declarations, calls or tests for named symbols (hybrid)."
    )(command)
    command = click.option(
        "--rank-pairs", is_flag=True, help="Score direct call pairs in either direction (implies --links)."
    )(command)
    return click.option("--links", is_flag=True, help="Include related definitions for direct calls (hybrid).")(command)


@cli.command()
@click.argument("query")
@click.option("--english-query", help="Search once with an agent-supplied English rendering of QUERY.")
@click.option("--mode", type=click.Choice(["hybrid", "dense", "bm25"]), default="hybrid", show_default=True)
@click.option("--refresh", is_flag=True, help="Update the index once before searching.")
@_retrieval_options
@click.option("--top-k", type=click.IntRange(min=1), default=10)
@click.option("--json", "json_output", is_flag=True)
@click.option("--daemon", "use_daemon", is_flag=True)
@click.pass_context
def search(ctx, query, mode, top_k, refresh, json_output, use_daemon, **retrieval):
    """Search indexed files."""
    with _command(ctx) as engine:
        options = dict(query=query, mode=mode, top_k=top_k, refresh=refresh, **retrieval)
        results = runtime.request(engine, "search", **options) if use_daemon else asyncio.run(engine.search(**options))
    _output(json_output, {"mode": mode, "hits": results})
    if not json_output:
        for hit in results:
            click.echo(f"{hit['source']}:{hit['start_line']}-{hit['end_line']}  {hit['score']:.4f}")
            click.echo(hit["content"])


@cli.command()
@click.option("--input", "source", type=click.File("rb"), required=True, help="JSON file or - for stdin.")
@click.option("--mode", type=click.Choice(["hybrid", "dense", "bm25"]), default="hybrid", show_default=True)
@click.option("--refresh", is_flag=True, help="Update the index once before searching.")
@_retrieval_options
@click.option("--top-k", type=click.IntRange(min=1), default=10)
@click.option("--json", "json_output", is_flag=True, flag_value=True, default=True, help="Emit JSON (the default).")
@click.pass_context
def search_batch(ctx, source, mode, top_k, refresh, json_output, **retrieval):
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
        _validate_search(queries[0], mode, top_k, **retrieval)
        async with engine.search_session(refresh=refresh) as session:
            return [
                {"query": query, "hits": await session.search(query, mode=mode, top_k=top_k, **retrieval)}
                for query in queries
            ]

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
@click.option("--performance", is_flag=True)
@click.pass_context
def stats(ctx, json_output, performance):
    """Show the active index size and model identifier."""
    with _command(ctx) as engine:
        if performance:
            data = runtime.status(engine)
            if data["running"]:
                data = runtime.request(engine, "stats")
            else:
                with engine._index.locked():
                    data.update(runtime.diagnostics(engine))
            return _display(data, json_output)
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


def _display(data, enabled):
    _output(enabled, data)
    if not enabled:
        for key, value in data.items():
            click.echo(f"{key}: {value}")


@cli.command()
@click.option("--json", "json_output", is_flag=True)
@click.pass_context
def doctor(ctx, json_output):
    """Report daemon, model and index health."""
    with _command(ctx) as engine:
        data = runtime.status(engine)
        data["model_present"] = bool(
            engine.settings.model_dir and (engine.settings.model_dir / engine.settings.model_file).is_file()
        )
        if data["running"]:
            data.update(runtime.request(engine, "stats"))
        else:
            data["index"] = asdict(engine.status())
        _display(data, json_output)


@cli.group()
def daemon():
    """Manage a local search process for this index."""


@daemon.command("status")
@click.option("--json", "json_output", is_flag=True)
@click.pass_context
def daemon_status(ctx, json_output):
    with _command(ctx) as engine:
        _display(runtime.status(engine), json_output)


@daemon.command("stop")
@click.option("--json", "json_output", is_flag=True)
@click.pass_context
def daemon_stop(ctx, json_output):
    with _command(ctx) as engine:
        data = runtime.status(engine)
        _display(runtime.request(engine, "stop") if data["running"] else data, json_output)


def _server_options(f):
    f = click.option(
        "--batch-size",
        type=click.IntRange(1, 8),
        default=1,
        show_default=True,
        help="Maximum simultaneous query embeddings.",
    )(f)
    f = click.option("--idle-timeout", type=click.IntRange(min=1), default=600, show_default=True)(f)
    f = click.option("--watch", is_flag=True, help="Refresh changed files before each search.")(f)
    return click.option("--profile/--no-profile", default=True)(f)


@daemon.command("start")
@_server_options
@click.option("--json", "json_output", is_flag=True)
@click.pass_context
def daemon_start(ctx, idle_timeout, watch, batch_size, profile, json_output):
    with _command(ctx) as engine:
        _display(runtime.start(engine, idle_timeout, watch, profile, batch_size), json_output)


@daemon.command("serve")
@_server_options
@click.pass_context
def daemon_serve(ctx, idle_timeout, watch, batch_size, profile):
    with _command(ctx) as engine:
        asyncio.run(runtime.Service(engine, idle_timeout, watch, profile, batch_size).run())


@cli.command()
def version():
    """Print the installed application version."""
    from importlib.metadata import version as installed

    click.echo(installed("hybridsearch"))


@cli.command()
@click.option("--check", is_flag=True, help="Look up the latest release without installing it.")
@click.option("--version", "requested", help="Install an exact release.")
@click.pass_context
def update(ctx, check, requested):
    """Update a dedicated wheel installation."""
    from . import updates

    if check:
        if requested:
            raise click.UsageError("Choose --check or --version.")
        try:
            click.echo(f"Installed {updates.metadata.version('hybridsearch')}, latest {updates.latest()}")
        except Exception as exc:
            raise click.ClickException(str(exc)) from exc
        return
    with _command(ctx) as engine:
        click.echo(updates.switch(engine, requested))


@cli.command()
@click.pass_context
def rollback(ctx):
    """Restore the previous verified wheel."""
    from . import updates

    with _command(ctx) as engine:
        click.echo(updates.switch(engine, rollback=True))
