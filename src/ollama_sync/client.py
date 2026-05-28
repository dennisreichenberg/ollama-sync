"""Ollama HTTP API client used to read tags and create models remotely."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass

import httpx


@dataclass(frozen=True)
class RemoteModel:
    """A model entry as reported by ``GET /api/tags``.

    ``name`` always carries the explicit ``model:tag`` form. Ollama returns
    ``llama3:latest`` (never bare ``llama3``), so equality is straightforward.
    """

    name: str
    digest: str
    size_bytes: int

    @property
    def model_tag(self) -> tuple[str, str]:
        if ":" in self.name:
            model, tag = self.name.split(":", 1)
            return model, tag
        return self.name, "latest"


class OllamaClient:
    """Minimal Ollama HTTP client tailored to sync needs."""

    def __init__(self, base_url: str, timeout: float = 30.0) -> None:
        self._base = base_url.rstrip("/")
        self._timeout = timeout

    def list_models(self) -> list[RemoteModel]:
        with httpx.Client(base_url=self._base, timeout=self._timeout) as c:
            resp = c.get("/api/tags")
            resp.raise_for_status()
            data = resp.json()
        return [_parse(m) for m in data.get("models", [])]

    def show_modelfile(self, name: str) -> str:
        """Return the Modelfile text for an existing local model."""
        with httpx.Client(base_url=self._base, timeout=self._timeout) as c:
            resp = c.post("/api/show", json={"name": name})
            resp.raise_for_status()
            return resp.json().get("modelfile", "")

    def create_from_modelfile(self, name: str, modelfile: str) -> Iterator[str]:
        """Stream ``POST /api/create`` status lines while a model is built remotely."""
        with httpx.Client(base_url=self._base, timeout=None) as c:
            with c.stream(
                "POST",
                "/api/create",
                json={"name": name, "modelfile": modelfile},
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    try:
                        payload = json.loads(line)
                        status = payload.get("status") or ""
                        if status:
                            yield status
                    except json.JSONDecodeError:
                        yield line

    def pull(self, name: str) -> Iterator[str]:
        """Stream ``POST /api/pull`` for the rare cases we let the remote pull itself."""
        with httpx.Client(base_url=self._base, timeout=None) as c:
            with c.stream("POST", "/api/pull", json={"name": name}) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    try:
                        payload = json.loads(line)
                        status = payload.get("status") or ""
                        if status:
                            yield status
                    except json.JSONDecodeError:
                        yield line


def _parse(raw: dict) -> RemoteModel:
    return RemoteModel(
        name=raw.get("name", "?"),
        digest=raw.get("digest", ""),
        size_bytes=int(raw.get("size", 0)),
    )
