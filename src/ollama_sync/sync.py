"""High-level push / pull / mirror operations."""

from __future__ import annotations

import shlex
import tarfile
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .client import OllamaClient
from .config import Host
from .diff import DiffResult, compute
from .transport import (
    ManifestRef,
    SshRunner,
    TransportError,
    blob_relpath,
    discover_local_manifest,
    discover_remote_manifest,
    manifest_relpath,
    remote_blob_present,
    remote_models_dir,
)


@dataclass
class SyncPlan:
    """What a single push/pull would do; useful for ``--dry-run`` previews."""

    model: str
    tag: str
    blobs_to_transfer: list[str]
    blobs_already_present: list[str]
    archive_size_estimate: int

    @property
    def display_name(self) -> str:
        return f"{self.model}:{self.tag}"


def normalize_model_ref(ref: str) -> tuple[str, str]:
    """``llama3`` -> ``('llama3', 'latest')`` ; ``llama3:8b`` -> ``('llama3', '8b')``."""
    if ":" in ref:
        model, tag = ref.split(":", 1)
        return model, tag
    return ref, "latest"


def diff_hosts(host_a: Host, host_b: Host) -> DiffResult:
    """Talk to both hosts' ``/api/tags`` and return the diff."""
    a = OllamaClient(host_a.ollama_url).list_models()
    b = OllamaClient(host_b.ollama_url).list_models()
    return compute(a, b)


def plan_push(
    source: Host,
    dest: Host,
    model: str,
    tag: str,
    source_runner_factory: Callable[[Host], SshRunner] = SshRunner,
    dest_runner_factory: Callable[[Host], SshRunner] = SshRunner,
) -> SyncPlan:
    """Plan an SSH-based transfer of ``model:tag`` from ``source`` to ``dest``.

    Looks up the source manifest, skips any blob already present on the
    destination, and returns the byte-count estimate of the resulting tarball.
    """
    manifest = _locate_manifest(source, model, tag, source_runner_factory)
    if manifest is None:
        raise TransportError(
            f"manifest for '{model}:{tag}' not found on source host '{source.name}'"
        )

    dest_runner = dest_runner_factory(dest)
    to_transfer: list[str] = []
    already: list[str] = []
    for digest in manifest.blob_digests:
        if remote_blob_present(dest_runner, digest, remote_models_dir(dest)):
            already.append(digest)
        else:
            to_transfer.append(digest)

    estimate = _archive_size_estimate(source, manifest, to_transfer, source_runner_factory)
    return SyncPlan(
        model=model,
        tag=tag,
        blobs_to_transfer=to_transfer,
        blobs_already_present=already,
        archive_size_estimate=estimate,
    )


def execute_push(
    source: Host,
    dest: Host,
    plan: SyncPlan,
    source_runner_factory: Callable[[Host], SshRunner] = SshRunner,
    dest_runner_factory: Callable[[Host], SshRunner] = SshRunner,
) -> None:
    """Actually move bytes for a planned push."""
    manifest = _locate_manifest(source, plan.model, plan.tag, source_runner_factory)
    if manifest is None:
        raise TransportError(
            f"manifest for '{plan.model}:{plan.tag}' disappeared on '{source.name}' between plan and execute"
        )

    with tempfile.TemporaryDirectory(prefix="ollama-sync-") as scratch:
        archive = Path(scratch) / f"{plan.model}_{plan.tag}.tar"
        _build_archive(source, manifest, plan.blobs_to_transfer, archive, source_runner_factory)
        dest_runner = dest_runner_factory(dest)
        remote_tmp = _remote_temp_path(dest_runner, archive.name)
        dest_runner.upload(archive, remote_tmp)
        _extract_remote(dest_runner, remote_tmp, remote_models_dir(dest))


def execute_mirror(
    source: Host,
    dest: Host,
    source_runner_factory: Callable[[Host], SshRunner] = SshRunner,
    dest_runner_factory: Callable[[Host], SshRunner] = SshRunner,
    progress: Callable[[str], None] | None = None,
) -> list[SyncPlan]:
    """Plan + execute push of every model present on ``source`` but missing on ``dest``.

    Returns the planned operations so a CLI can print a summary table.
    Models present on both hosts with different digests are also re-pushed.
    """
    diff = diff_hosts(source, dest)
    plans: list[SyncPlan] = []
    targets = diff.only_in_a + diff.digest_mismatch
    for ref in targets:
        model, tag = normalize_model_ref(ref)
        if progress:
            progress(f"planning {model}:{tag}")
        plan = plan_push(source, dest, model, tag, source_runner_factory, dest_runner_factory)
        plans.append(plan)
        if progress:
            progress(f"pushing {model}:{tag}")
        execute_push(source, dest, plan, source_runner_factory, dest_runner_factory)
    return plans


# ----- internals -----

def _locate_manifest(
    host: Host,
    model: str,
    tag: str,
    runner_factory: Callable[[Host], SshRunner],
) -> ManifestRef | None:
    if host.has_ssh:
        return discover_remote_manifest(runner_factory(host), host, model, tag)
    return discover_local_manifest(host, model, tag)


def _archive_size_estimate(
    source: Host,
    manifest: ManifestRef,
    digests: list[str],
    runner_factory: Callable[[Host], SshRunner],
) -> int:
    """Best-effort byte estimate; remote stat failures fall back to 0."""
    if not source.has_ssh:
        base = Path(source.models_dir).expanduser()
        total = 0
        for d in digests:
            blob = base / blob_relpath(d)
            if blob.is_file():
                total += blob.stat().st_size
        return total
    runner = runner_factory(source)
    total = 0
    for d in digests:
        rel = blob_relpath(d)
        quoted = shlex.quote(f"{source.models_dir}/{rel}")
        try:
            out = runner.run(f"stat -c %s {quoted} 2>/dev/null || echo 0", capture=True)
            total += int(out.strip() or "0")
        except TransportError:
            continue
    return total


def _build_archive(
    source: Host,
    manifest: ManifestRef,
    digests: list[str],
    archive_path: Path,
    runner_factory: Callable[[Host], SshRunner],
) -> None:
    """Build a tarball at ``archive_path`` containing the manifest + listed blobs.

    Paths inside the tar are stored relative to ``models_dir`` so that extracting
    on the destination with ``-C <models_dir>`` lands them in the right place.
    """
    if source.has_ssh:
        _build_archive_remote(source, manifest, digests, archive_path, runner_factory)
        return
    base = Path(source.models_dir).expanduser()
    with tarfile.open(archive_path, "w") as tar:
        manifest_arc = manifest_relpath(manifest.model, manifest.tag)
        tar.add(base / manifest_arc, arcname=manifest_arc)
        for digest in digests:
            rel = blob_relpath(digest)
            blob = base / rel
            if blob.is_file():
                tar.add(blob, arcname=rel)


def _build_archive_remote(
    source: Host,
    manifest: ManifestRef,
    digests: list[str],
    archive_path: Path,
    runner_factory: Callable[[Host], SshRunner],
) -> None:
    """Build a tar on the remote source, then SCP it back to ``archive_path``.

    Using ``tar -C <models_dir>`` keeps paths relative inside the archive.
    """
    runner = runner_factory(source)
    members = [manifest_relpath(manifest.model, manifest.tag)]
    members.extend(blob_relpath(d) for d in digests)
    quoted_members = " ".join(shlex.quote(m) for m in members)
    remote_archive = _remote_temp_path(runner, archive_path.name)
    cmd = (
        f"tar -C {shlex.quote(source.models_dir)} "
        f"-cf {shlex.quote(remote_archive)} {quoted_members}"
    )
    runner.run(cmd)
    runner.download(remote_archive, archive_path)
    runner.run(f"rm -f {shlex.quote(remote_archive)}")


def _extract_remote(runner: SshRunner, remote_archive: str, models_dir: str) -> None:
    """Untar ``remote_archive`` into ``models_dir`` on the destination."""
    cmd = (
        f"mkdir -p {shlex.quote(models_dir)} && "
        f"tar -C {shlex.quote(models_dir)} -xf {shlex.quote(remote_archive)} && "
        f"rm -f {shlex.quote(remote_archive)}"
    )
    runner.run(cmd)


def _remote_temp_path(runner: SshRunner, filename: str) -> str:
    """Pick a temp filename in ``/tmp`` on the remote host."""
    safe = filename.replace("/", "_")
    return f"/tmp/ollama-sync-{safe}"
