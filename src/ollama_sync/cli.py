"""CLI entry point for ollama-sync."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import httpx
import typer
from rich import box
from rich.console import Console
from rich.table import Table

from . import __version__
from . import config as cfg
from . import sync as sync_mod
from .diff import DiffResult
from .transport import TransportError

app = typer.Typer(
    name="ollama-sync",
    help="Sync Ollama models and tags between multiple hosts via SSH or HTTP.",
    add_completion=False,
    no_args_is_help=True,
)
console = Console()
err = Console(stderr=True)

logger = logging.getLogger("ollama_sync")


def _setup_logging(verbose: bool) -> None:
    """Configure structured-ish logs to stderr; ASCII-only so CP1252 stays happy."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )


def _load_config(path: Path | None) -> cfg.Config:
    try:
        return cfg.load(path)
    except Exception as exc:
        err.print(f"[red]Failed to load config:[/red] {exc}")
        raise typer.Exit(2) from exc


def _print_diff(host_a_name: str, host_b_name: str, result: DiffResult) -> None:
    table = Table(
        title=f"Diff: {host_a_name} vs {host_b_name}",
        box=box.ROUNDED,
        border_style="dim",
    )
    table.add_column("Category", style="bold")
    table.add_column("Model:Tag", style="cyan")

    for name in result.only_in_a:
        table.add_row(f"only on {host_a_name}", name)
    for name in result.only_in_b:
        table.add_row(f"only on {host_b_name}", name)
    for name in result.digest_mismatch:
        table.add_row("digest mismatch", name)
    if result.is_in_sync:
        table.add_row("in sync", f"({len(result.in_both)} models match)")

    console.print(table)
    if not result.is_in_sync:
        console.print(
            f"[yellow]Out of sync:[/yellow] "
            f"{len(result.only_in_a)} only-on-{host_a_name}, "
            f"{len(result.only_in_b)} only-on-{host_b_name}, "
            f"{len(result.digest_mismatch)} digest mismatches"
        )


@app.command("diff")
def cmd_diff(
    host_a: str = typer.Argument(..., help="Name in config or URL/SSH ref for host A."),
    host_b: str = typer.Argument(..., help="Name in config or URL/SSH ref for host B."),
    config_path: Path | None = typer.Option(
        None, "--config", "-c", help="Path to ollama-sync config (default: ~/.ollama-sync/config.yaml)."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
) -> None:
    """List which models/tags exist on A but not B (and vice versa)."""
    _setup_logging(verbose)
    config = _load_config(config_path)
    a = config.get(host_a)
    b = config.get(host_b)

    try:
        result = sync_mod.diff_hosts(a, b)
    except httpx.HTTPError as exc:
        err.print(f"[red]Cannot reach Ollama:[/red] {exc}")
        raise typer.Exit(1) from exc

    _print_diff(a.name, b.name, result)
    if not result.is_in_sync:
        raise typer.Exit(1)


@app.command("push")
def cmd_push(
    model_ref: str = typer.Argument(..., help="Model reference, e.g. 'llama3' or 'llama3:8b'."),
    from_: str = typer.Option(..., "--from", help="Source host (name or ref)."),
    to: str = typer.Option(..., "--to", help="Destination host (name or ref)."),
    config_path: Path | None = typer.Option(None, "--config", "-c"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Plan only; don't transfer bytes."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Copy a model from --from host to --to host via SSH+tar."""
    _setup_logging(verbose)
    config = _load_config(config_path)
    source = config.get(from_)
    dest = config.get(to)
    model, tag = sync_mod.normalize_model_ref(model_ref)

    try:
        plan = sync_mod.plan_push(source, dest, model, tag)
    except TransportError as exc:
        err.print(f"[red]Cannot plan push:[/red] {exc}")
        raise typer.Exit(1) from exc

    _print_plan(source.name, dest.name, plan)
    if dry_run:
        console.print("[dim]--dry-run: no bytes transferred.[/dim]")
        return

    try:
        sync_mod.execute_push(source, dest, plan)
    except TransportError as exc:
        err.print(f"[red]Push failed:[/red] {exc}")
        raise typer.Exit(1) from exc
    console.print(f"[green]+[/green] pushed [bold]{plan.display_name}[/bold] to {dest.name}")


@app.command("pull")
def cmd_pull(
    model_ref: str = typer.Argument(..., help="Model reference, e.g. 'llama3' or 'llama3:8b'."),
    from_: str = typer.Option(..., "--from", help="Source host (name or ref)."),
    to: str = typer.Option(..., "--to", help="Destination host (name or ref)."),
    config_path: Path | None = typer.Option(None, "--config", "-c"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Symmetric counterpart to push; copies from --from to --to."""
    cmd_push(
        model_ref=model_ref,
        from_=from_,
        to=to,
        config_path=config_path,
        dry_run=dry_run,
        verbose=verbose,
    )


@app.command("mirror")
def cmd_mirror(
    host_a: str = typer.Argument(..., help="Source host (everything missing on B will be pushed)."),
    host_b: str = typer.Argument(..., help="Destination host."),
    config_path: Path | None = typer.Option(None, "--config", "-c"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """One-way mirror: push everything on A that B is missing or has a different digest of."""
    _setup_logging(verbose)
    config = _load_config(config_path)
    source = config.get(host_a)
    dest = config.get(host_b)

    diff = sync_mod.diff_hosts(source, dest)
    _print_diff(source.name, dest.name, diff)
    targets = diff.only_in_a + diff.digest_mismatch
    if not targets:
        console.print("[green]Already in sync.[/green]")
        return

    plans = []
    for ref in targets:
        model, tag = sync_mod.normalize_model_ref(ref)
        try:
            plans.append(sync_mod.plan_push(source, dest, model, tag))
        except TransportError as exc:
            err.print(f"[yellow]Skipping {ref}:[/yellow] {exc}")

    for plan in plans:
        _print_plan(source.name, dest.name, plan)

    if dry_run:
        console.print("[dim]--dry-run: no bytes transferred.[/dim]")
        return

    for plan in plans:
        try:
            sync_mod.execute_push(source, dest, plan)
        except TransportError as exc:
            err.print(f"[yellow]Skipping {plan.display_name}:[/yellow] {exc}")
            continue
        console.print(f"[green]+[/green] {plan.display_name} -> {dest.name}")


@app.command("version")
def cmd_version() -> None:
    """Print ollama-sync's version."""
    console.print(f"ollama-sync {__version__}")


def _print_plan(source_name: str, dest_name: str, plan) -> None:
    table = Table(
        title=f"Plan: push {plan.display_name} ({source_name} -> {dest_name})",
        box=box.ROUNDED,
        border_style="dim",
    )
    table.add_column("What", style="bold")
    table.add_column("Value", style="cyan")
    table.add_row("blobs to transfer", str(len(plan.blobs_to_transfer)))
    table.add_row("blobs already on dest", str(len(plan.blobs_already_present)))
    size_mb = plan.archive_size_estimate / (1024 * 1024) if plan.archive_size_estimate else 0.0
    table.add_row("archive size estimate", f"{size_mb:.1f} MB")
    console.print(table)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
