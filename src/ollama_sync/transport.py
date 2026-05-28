"""Transport helpers for moving raw Ollama model artefacts between hosts.

Ollama stores models in two pieces under ``models_dir``:

* ``manifests/registry.ollama.ai/library/<model>/<tag>`` -- JSON pointer file
  listing layer digests.
* ``blobs/sha256-<hex>`` -- the raw content-addressed layers.

The push/pull path is therefore:

1. Read the manifest on the source host.
2. Tar manifest + referenced blobs into a temp archive.
3. SCP the archive to the destination host.
4. Untar into the destination ``models_dir`` (Ollama picks the model up
   automatically the next time ``GET /api/tags`` is called).

When SSH is not configured for either side, we fall back to the
``ollama show + ollama create`` HTTP variant (Variante a). That path is lossy
for large quantised models because the destination must re-pull the base
weights, so we surface a warning.
"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .config import Host


class TransportError(RuntimeError):
    """Raised when SSH/SCP commands fail or required tools are missing."""


@dataclass(frozen=True)
class ManifestRef:
    """A reference to a model manifest discovered on a host."""

    model: str
    tag: str
    manifest_path: str
    blob_digests: tuple[str, ...]


def manifest_relpath(model: str, tag: str) -> str:
    """Path of the manifest pointer file relative to ``models_dir``.

    Ollama publishes models under ``manifests/registry.ollama.ai/library/<model>/<tag>``
    for first-party models. Custom and HuggingFace mirrors live under different
    prefixes, but the convention is stable enough for the MVP.
    """
    return f"manifests/registry.ollama.ai/library/{model}/{tag}"


def parse_manifest(text: str) -> tuple[str, ...]:
    """Extract the ``sha256:...`` blob digests referenced by a manifest JSON string."""
    payload = json.loads(text)
    digests: list[str] = []
    config = payload.get("config") or {}
    if isinstance(config, dict) and config.get("digest"):
        digests.append(str(config["digest"]))
    for layer in payload.get("layers") or []:
        if isinstance(layer, dict) and layer.get("digest"):
            digests.append(str(layer["digest"]))
    out: list[str] = []
    seen: set[str] = set()
    for d in digests:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return tuple(out)


def blob_relpath(digest: str) -> str:
    """Translate ``sha256:abc...`` into ``blobs/sha256-abc...`` (Ollama's on-disk format)."""
    if ":" in digest:
        algo, hexpart = digest.split(":", 1)
        return f"blobs/{algo}-{hexpart}"
    return f"blobs/{digest}"


class SshRunner:
    """Thin wrapper around the system ``ssh`` / ``scp`` binaries.

    Tests inject a fake runner with the same surface area, so we keep this
    intentionally small.
    """

    def __init__(self, host: Host) -> None:
        if not host.has_ssh:
            raise TransportError(f"Host '{host.name}' has no ssh_target configured")
        self._host = host
        self._ssh = shutil.which("ssh")
        self._scp = shutil.which("scp")
        if not self._ssh or not self._scp:
            raise TransportError("ssh/scp binaries not found on PATH")

    @property
    def target(self) -> str:
        return self._host.ssh_target or ""

    def run(self, remote_cmd: str, *, capture: bool = False) -> str:
        """Run a remote shell command; raise on non-zero. Returns stdout when ``capture``."""
        args = [self._ssh, "-p", str(self._host.ssh_port), self.target, remote_cmd]
        result = subprocess.run(
            args,
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise TransportError(
                f"ssh '{remote_cmd}' on {self.target} failed: {result.stderr.strip() or result.stdout.strip()}"
            )
        return result.stdout if capture else ""

    def upload(self, local_path: Path, remote_path: str) -> None:
        args = [
            self._scp,
            "-P",
            str(self._host.ssh_port),
            str(local_path),
            f"{self.target}:{remote_path}",
        ]
        result = subprocess.run(args, check=False, capture_output=True, text=True)
        if result.returncode != 0:
            raise TransportError(f"scp upload to {self.target} failed: {result.stderr.strip()}")

    def download(self, remote_path: str, local_path: Path) -> None:
        args = [
            self._scp,
            "-P",
            str(self._host.ssh_port),
            f"{self.target}:{remote_path}",
            str(local_path),
        ]
        result = subprocess.run(args, check=False, capture_output=True, text=True)
        if result.returncode != 0:
            raise TransportError(f"scp download from {self.target} failed: {result.stderr.strip()}")


def remote_models_dir(host: Host) -> str:
    """Resolve ``host.models_dir`` for shell use; we leave ``~`` expansion to the remote shell."""
    return host.models_dir


def remote_read(runner: SshRunner, relpath: str, models_dir: str) -> str:
    """Read a small text file under ``models_dir`` on the remote host."""
    quoted = shlex.quote(f"{models_dir}/{relpath}")
    return runner.run(f"cat {quoted}", capture=True)


def remote_blob_present(runner: SshRunner, digest: str, models_dir: str) -> bool:
    """Probe for a blob on the remote host. Uses a shell one-liner so any runner
    that implements ``run(cmd, capture=True)`` -- including the test fake -- works.
    """
    rel = blob_relpath(digest)
    quoted = shlex.quote(f"{models_dir}/{rel}")
    out = runner.run(
        f"[ -f {quoted} ] && echo present || echo missing",
        capture=True,
    )
    return out.strip() == "present"


def discover_local_manifest(host: Host, model: str, tag: str) -> ManifestRef | None:
    """Locate a manifest on the *local* filesystem (for source=local push)."""
    base = Path(host.models_dir).expanduser()
    manifest = base / manifest_relpath(model, tag)
    if not manifest.is_file():
        return None
    digests = parse_manifest(manifest.read_text(encoding="utf-8"))
    return ManifestRef(
        model=model,
        tag=tag,
        manifest_path=str(manifest),
        blob_digests=digests,
    )


def discover_remote_manifest(
    runner: SshRunner, host: Host, model: str, tag: str
) -> ManifestRef | None:
    """Locate a manifest on a remote host via SSH."""
    rel = manifest_relpath(model, tag)
    try:
        text = remote_read(runner, rel, remote_models_dir(host))
    except TransportError:
        return None
    digests = parse_manifest(text)
    return ManifestRef(
        model=model,
        tag=tag,
        manifest_path=f"{host.models_dir}/{rel}",
        blob_digests=digests,
    )
