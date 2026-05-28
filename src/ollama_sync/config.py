"""Configuration loader for ollama-sync.

Reads a YAML file describing the host inventory. By default we look at
``~/.ollama-sync/config.yaml`` but the path can be overridden via the
``--config`` flag or the ``OLLAMA_SYNC_CONFIG`` environment variable.

Example file::

    hosts:
      - name: local
        ollama_url: http://localhost:11434
      - name: ionos
        ollama_url: http://10.0.0.5:11434
        ssh_target: trader@217.160.192.248
        ssh_port: 22
        models_dir: /usr/share/ollama/.ollama/models
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path.home() / ".ollama-sync" / "config.yaml"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODELS_DIR = "~/.ollama/models"


@dataclass(frozen=True)
class Host:
    """A reachable Ollama host.

    ``ssh_target`` is optional; when missing, transport falls back to HTTP
    (``ollama create`` from a Modelfile) for the push/pull commands.
    """

    name: str
    ollama_url: str = DEFAULT_OLLAMA_URL
    ssh_target: str | None = None
    ssh_port: int = 22
    models_dir: str = DEFAULT_MODELS_DIR

    @property
    def has_ssh(self) -> bool:
        return bool(self.ssh_target)


@dataclass
class Config:
    hosts: list[Host] = field(default_factory=list)

    def get(self, name: str) -> Host:
        """Look up a host by name or return a synthetic ``Host`` for raw URLs/SSH targets.

        This means ``ollama-sync diff localhost remote`` works without a config file
        when ``localhost`` resolves to ``http://localhost:11434`` and ``remote`` is a
        URL or SSH target on the command line.
        """
        for h in self.hosts:
            if h.name == name:
                return h
        return _synthesize(name)


def _synthesize(reference: str) -> Host:
    """Create a host from a bare CLI reference (URL, host:port, ssh target, alias)."""
    if reference in ("local", "localhost"):
        return Host(name=reference, ollama_url=DEFAULT_OLLAMA_URL)
    if reference.startswith("http://") or reference.startswith("https://"):
        return Host(name=reference, ollama_url=reference)
    if "@" in reference and not reference.startswith("http"):
        return Host(name=reference, ollama_url=DEFAULT_OLLAMA_URL, ssh_target=reference)
    if ":" in reference and "/" not in reference and "@" not in reference:
        return Host(name=reference, ollama_url=f"http://{reference}")
    return Host(name=reference, ollama_url=f"http://{reference}:11434")


def load(path: Path | None = None) -> Config:
    """Load a config file. Missing files yield an empty ``Config``."""
    resolved = path or _resolve_path()
    if not resolved.is_file():
        return Config()
    with resolved.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return _parse(raw)


def _resolve_path() -> Path:
    env = os.environ.get("OLLAMA_SYNC_CONFIG")
    if env:
        return Path(env).expanduser()
    return DEFAULT_CONFIG_PATH


def _parse(raw: dict) -> Config:
    hosts_raw = raw.get("hosts") or []
    hosts: list[Host] = []
    for entry in hosts_raw:
        if not isinstance(entry, dict) or "name" not in entry:
            continue
        hosts.append(
            Host(
                name=entry["name"],
                ollama_url=entry.get("ollama_url", DEFAULT_OLLAMA_URL),
                ssh_target=entry.get("ssh_target"),
                ssh_port=int(entry.get("ssh_port", 22)),
                models_dir=entry.get("models_dir", DEFAULT_MODELS_DIR),
            )
        )
    return Config(hosts=hosts)
