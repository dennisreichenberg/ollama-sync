"""Unit tests for ollama-sync.

All Ollama HTTP calls are mocked. No real `ollama pull` happens at any point.
"""

from __future__ import annotations

import json
import tarfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from ollama_sync import cli as cli_mod
from ollama_sync import config as cfg_mod
from ollama_sync import sync as sync_mod
from ollama_sync import transport
from ollama_sync.client import OllamaClient, RemoteModel, _parse
from ollama_sync.config import Config, Host, _synthesize
from ollama_sync.diff import compute
from ollama_sync.transport import (
    TransportError,
    blob_relpath,
    manifest_relpath,
    parse_manifest,
)

# ---------- config ----------

def test_synthesize_localhost():
    h = _synthesize("localhost")
    assert h.ollama_url == "http://localhost:11434"
    assert h.ssh_target is None


def test_synthesize_url():
    h = _synthesize("http://10.0.0.5:11434")
    assert h.ollama_url == "http://10.0.0.5:11434"


def test_synthesize_ssh_target():
    h = _synthesize("user@example.com")
    assert h.ssh_target == "user@example.com"
    assert h.has_ssh


def test_synthesize_bare_hostname():
    h = _synthesize("vps")
    assert h.ollama_url == "http://vps:11434"


def test_config_get_uses_named_host():
    config = Config(hosts=[Host(name="vps", ollama_url="http://1.2.3.4:11434", ssh_target="trader@1.2.3.4")])
    h = config.get("vps")
    assert h.ssh_target == "trader@1.2.3.4"


def test_config_get_falls_back_to_synthesis():
    config = Config()
    h = config.get("localhost")
    assert h.ollama_url == "http://localhost:11434"


def test_config_load_missing_file(tmp_path):
    config = cfg_mod.load(tmp_path / "missing.yaml")
    assert config.hosts == []


def test_config_load_parses_hosts(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        """
hosts:
  - name: local
    ollama_url: http://localhost:11434
  - name: ionos
    ollama_url: http://10.0.0.5:11434
    ssh_target: trader@10.0.0.5
    ssh_port: 2222
    models_dir: /var/ollama/models
""",
        encoding="utf-8",
    )
    config = cfg_mod.load(path)
    assert len(config.hosts) == 2
    ionos = next(h for h in config.hosts if h.name == "ionos")
    assert ionos.ssh_target == "trader@10.0.0.5"
    assert ionos.ssh_port == 2222
    assert ionos.models_dir == "/var/ollama/models"


def test_config_load_skips_invalid_entries(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("hosts:\n  - not_a_dict\n  - name: ok\n", encoding="utf-8")
    config = cfg_mod.load(path)
    assert len(config.hosts) == 1
    assert config.hosts[0].name == "ok"


# ---------- client / parse ----------

def test_parse_remote_model():
    raw = {"name": "llama3:latest", "digest": "sha256:abc", "size": 1234}
    m = _parse(raw)
    assert m.name == "llama3:latest"
    assert m.digest == "sha256:abc"
    assert m.size_bytes == 1234


def test_remote_model_split():
    m = RemoteModel(name="llama3:8b", digest="d", size_bytes=0)
    assert m.model_tag == ("llama3", "8b")


def test_remote_model_default_tag():
    m = RemoteModel(name="bare", digest="d", size_bytes=0)
    assert m.model_tag == ("bare", "latest")


def test_list_models_via_httpx():
    raw = {
        "models": [
            {"name": "llama3:latest", "digest": "sha256:a", "size": 1},
            {"name": "mistral:7b", "digest": "sha256:b", "size": 2},
        ]
    }
    mock_resp = MagicMock()
    mock_resp.json.return_value = raw
    mock_resp.raise_for_status = MagicMock()

    with patch("httpx.Client") as MockClient:
        ctx = MockClient.return_value.__enter__.return_value
        ctx.get.return_value = mock_resp
        client = OllamaClient("http://x")
        result = client.list_models()
    names = {m.name for m in result}
    assert names == {"llama3:latest", "mistral:7b"}


# ---------- diff ----------

def _m(name: str, digest: str = "sha256:x") -> RemoteModel:
    return RemoteModel(name=name, digest=digest, size_bytes=0)


def test_diff_only_in_a():
    result = compute([_m("a:latest")], [])
    assert result.only_in_a == ["a:latest"]
    assert result.only_in_b == []
    assert result.in_both == []
    assert not result.is_in_sync


def test_diff_only_in_b():
    result = compute([], [_m("b:latest")])
    assert result.only_in_b == ["b:latest"]
    assert not result.is_in_sync


def test_diff_intersection_sorted():
    a = [_m("z:latest"), _m("a:latest")]
    b = [_m("a:latest"), _m("z:latest")]
    result = compute(a, b)
    assert result.only_in_a == []
    assert result.only_in_b == []
    assert result.in_both == ["a:latest", "z:latest"]
    assert result.is_in_sync


def test_diff_digest_mismatch():
    a = [_m("x:latest", digest="sha256:1")]
    b = [_m("x:latest", digest="sha256:2")]
    result = compute(a, b)
    assert result.digest_mismatch == ["x:latest"]
    assert not result.is_in_sync


def test_diff_empty_digest_does_not_trigger_mismatch():
    """If either side reports no digest we skip mismatch detection (Ollama omits the field for some builds)."""
    a = [_m("x:latest", digest="")]
    b = [_m("x:latest", digest="sha256:2")]
    result = compute(a, b)
    assert result.digest_mismatch == []


# ---------- transport helpers ----------

def test_manifest_relpath():
    assert manifest_relpath("llama3", "8b") == "manifests/registry.ollama.ai/library/llama3/8b"


def test_blob_relpath_with_prefix():
    assert blob_relpath("sha256:abc") == "blobs/sha256-abc"


def test_blob_relpath_without_prefix():
    assert blob_relpath("abc") == "blobs/abc"


def test_parse_manifest_extracts_digests():
    text = json.dumps(
        {
            "config": {"digest": "sha256:cfg"},
            "layers": [
                {"digest": "sha256:layer1"},
                {"digest": "sha256:layer2"},
                {"digest": "sha256:cfg"},
            ],
        }
    )
    digests = parse_manifest(text)
    assert digests == ("sha256:cfg", "sha256:layer1", "sha256:layer2")


def test_parse_manifest_no_layers():
    text = json.dumps({})
    assert parse_manifest(text) == ()


def test_discover_local_manifest(tmp_path):
    models = tmp_path
    manifest_path = models / manifest_relpath("dummy", "v1")
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        json.dumps({"layers": [{"digest": "sha256:abc"}]}), encoding="utf-8"
    )
    host = Host(name="local", models_dir=str(models))
    ref = transport.discover_local_manifest(host, "dummy", "v1")
    assert ref is not None
    assert ref.blob_digests == ("sha256:abc",)


def test_discover_local_manifest_missing(tmp_path):
    host = Host(name="local", models_dir=str(tmp_path))
    assert transport.discover_local_manifest(host, "missing", "tag") is None


# ---------- sync (push / mirror) using a FakeRunner ----------

class FakeRunner:
    """Drop-in replacement for SshRunner that operates on local tmp paths.

    We model the remote host as a directory in tmp; "scp" becomes shutil.copy
    and "ssh" becomes filesystem checks. This lets us exercise the full
    push/mirror plumbing without spawning real ssh.
    """

    def __init__(self, host: Host) -> None:
        self._host = host
        if not host.has_ssh:
            raise TransportError("no ssh_target")
        # The "host" here points to a tmp dir on the real fs.
        self.root = Path(host.ssh_target.split(":", 1)[-1] if ":" in host.ssh_target else host.ssh_target)
        self.root.mkdir(parents=True, exist_ok=True)
        self.commands: list[str] = []
        self.uploads: list[tuple[Path, str]] = []
        self.downloads: list[tuple[str, Path]] = []

    def run(self, cmd: str, *, capture: bool = False) -> str:
        self.commands.append(cmd)
        if cmd.startswith("cat "):
            # ``cat '<path>'``
            quoted = cmd[len("cat "):].strip().strip("'")
            return Path(quoted).read_text(encoding="utf-8") if capture else ""
        if cmd.startswith("[ -f "):
            parts = cmd.split("'")
            if len(parts) >= 2:
                return "present\n" if Path(parts[1]).is_file() else "missing\n"
            return "missing\n"
        if cmd.startswith("stat -c"):
            # take the path between quotes
            parts = cmd.split("'")
            if len(parts) >= 2:
                p = Path(parts[1])
                return f"{p.stat().st_size}\n" if p.is_file() else "0\n"
            return "0\n"
        if cmd.startswith("tar -C "):
            # Local tar build: parse "-C <dir> -cf <archive> <members>".
            tokens = _split_quoted(cmd)
            # tokens like ['tar', '-C', dir, '-cf', archive, *members]
            c_idx = tokens.index("-C")
            f_idx = tokens.index("-cf")
            base = Path(tokens[c_idx + 1])
            archive = Path(tokens[f_idx + 1])
            members = tokens[f_idx + 2:]
            with tarfile.open(archive, "w") as tar:
                for m in members:
                    tar.add(base / m, arcname=m)
            return ""
        if cmd.startswith("mkdir -p "):
            # combined mkdir/tar/rm one-liner used by _extract_remote
            return self._handle_extract(cmd)
        if cmd.startswith("rm -f "):
            return ""
        return ""

    def upload(self, local_path: Path, remote_path: str) -> None:
        self.uploads.append((local_path, remote_path))
        Path(remote_path).parent.mkdir(parents=True, exist_ok=True)
        Path(remote_path).write_bytes(local_path.read_bytes())

    def download(self, remote_path: str, local_path: Path) -> None:
        self.downloads.append((remote_path, local_path))
        local_path.write_bytes(Path(remote_path).read_bytes())

    def _handle_extract(self, cmd: str) -> str:
        # "mkdir -p '<dir>' && tar -C '<dir>' -xf '<archive>' && rm -f '<archive>'"
        tokens = _split_quoted(cmd)
        dir_idx = tokens.index("-C")
        f_idx = tokens.index("-xf")
        target = Path(tokens[dir_idx + 1])
        archive = Path(tokens[f_idx + 1])
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r") as tar:
            tar.extractall(target)
        archive.unlink(missing_ok=True)
        return ""


def _split_quoted(cmd: str) -> list[str]:
    """Tokenize a shell command that uses single-quoted args."""
    import shlex as _shlex
    return _shlex.split(cmd)


def _seed_source(models_dir: Path, model: str, tag: str, blob: bytes) -> str:
    """Plant a minimal manifest+blob pair on a tmp models_dir, returns the blob digest."""
    import hashlib
    digest = "sha256:" + hashlib.sha256(blob).hexdigest()
    manifest = {"layers": [{"digest": digest}]}
    manifest_path = models_dir / manifest_relpath(model, tag)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    blob_path = models_dir / blob_relpath(digest)
    blob_path.parent.mkdir(parents=True, exist_ok=True)
    blob_path.write_bytes(blob)
    return digest


def test_normalize_model_ref():
    assert sync_mod.normalize_model_ref("llama3") == ("llama3", "latest")
    assert sync_mod.normalize_model_ref("llama3:8b") == ("llama3", "8b")


def test_plan_push_local_to_remote(tmp_path):
    src_models = tmp_path / "src" / "models"
    dest_models = tmp_path / "dest" / "models"
    src_models.mkdir(parents=True)
    dest_models.mkdir(parents=True)
    _seed_source(src_models, "tiny", "v1", b"hello")

    source = Host(name="src", models_dir=str(src_models))
    dest = Host(name="dest", ssh_target=str(dest_models), models_dir=str(dest_models))

    plan = sync_mod.plan_push(source, dest, "tiny", "v1", dest_runner_factory=FakeRunner)
    assert plan.model == "tiny" and plan.tag == "v1"
    assert len(plan.blobs_to_transfer) == 1
    assert plan.blobs_already_present == []
    assert plan.archive_size_estimate == len(b"hello")


def test_plan_push_skips_existing_blob(tmp_path):
    src_models = tmp_path / "src" / "models"
    dest_models = tmp_path / "dest" / "models"
    src_models.mkdir(parents=True)
    dest_models.mkdir(parents=True)
    digest = _seed_source(src_models, "tiny", "v1", b"hello")
    # Pre-place the same blob on the destination.
    blob_dest = dest_models / blob_relpath(digest)
    blob_dest.parent.mkdir(parents=True, exist_ok=True)
    blob_dest.write_bytes(b"hello")

    source = Host(name="src", models_dir=str(src_models))
    dest = Host(name="dest", ssh_target=str(dest_models), models_dir=str(dest_models))

    plan = sync_mod.plan_push(source, dest, "tiny", "v1", dest_runner_factory=FakeRunner)
    assert plan.blobs_to_transfer == []
    assert plan.blobs_already_present == [digest]


def test_plan_push_missing_manifest_raises(tmp_path):
    src_models = tmp_path / "src" / "models"
    dest_models = tmp_path / "dest" / "models"
    src_models.mkdir(parents=True)
    dest_models.mkdir(parents=True)
    source = Host(name="src", models_dir=str(src_models))
    dest = Host(name="dest", ssh_target=str(dest_models), models_dir=str(dest_models))
    with pytest.raises(TransportError):
        sync_mod.plan_push(source, dest, "missing", "v1", dest_runner_factory=FakeRunner)


def test_execute_push_transfers_blob(tmp_path):
    src_models = tmp_path / "src" / "models"
    dest_models = tmp_path / "dest" / "models"
    src_models.mkdir(parents=True)
    dest_models.mkdir(parents=True)
    digest = _seed_source(src_models, "tiny", "v1", b"hello world")

    source = Host(name="src", models_dir=str(src_models))
    dest = Host(name="dest", ssh_target=str(dest_models), models_dir=str(dest_models))

    plan = sync_mod.plan_push(source, dest, "tiny", "v1", dest_runner_factory=FakeRunner)
    sync_mod.execute_push(source, dest, plan, dest_runner_factory=FakeRunner)

    # Verify the manifest + blob landed on the destination.
    dest_manifest = dest_models / manifest_relpath("tiny", "v1")
    dest_blob = dest_models / blob_relpath(digest)
    assert dest_manifest.is_file()
    assert dest_blob.is_file()
    assert dest_blob.read_bytes() == b"hello world"


def test_diff_hosts_uses_clients(tmp_path):
    """End-to-end diff_hosts call with both Ollama clients mocked."""
    a_resp = {"models": [{"name": "a:latest", "digest": "sha256:a", "size": 0}]}
    b_resp = {"models": [{"name": "b:latest", "digest": "sha256:b", "size": 0}]}

    seq = [a_resp, b_resp]

    def fake_get(*args, **kwargs):
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        resp.json.return_value = seq.pop(0)
        return resp

    with patch("httpx.Client") as MockClient:
        ctx = MockClient.return_value.__enter__.return_value
        ctx.get.side_effect = fake_get
        source = Host(name="a", ollama_url="http://a:11434")
        dest = Host(name="b", ollama_url="http://b:11434")
        result = sync_mod.diff_hosts(source, dest)

    assert result.only_in_a == ["a:latest"]
    assert result.only_in_b == ["b:latest"]


# ---------- CLI smoke ----------

def test_cli_version():
    runner = CliRunner()
    result = runner.invoke(cli_mod.app, ["version"])
    assert result.exit_code == 0
    assert "ollama-sync" in result.stdout


def test_cli_diff_in_sync_returns_zero():
    runner = CliRunner()
    same = {"models": [{"name": "a:latest", "digest": "sha256:x", "size": 0}]}

    def fake_get(*args, **kwargs):
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        resp.json.return_value = same
        return resp

    with patch("httpx.Client") as MockClient:
        ctx = MockClient.return_value.__enter__.return_value
        ctx.get.side_effect = fake_get
        result = runner.invoke(cli_mod.app, ["diff", "localhost", "http://10.0.0.5:11434"])
    assert result.exit_code == 0
    assert "in sync" in result.stdout.lower()


def test_cli_diff_out_of_sync_returns_nonzero():
    runner = CliRunner()
    a_resp = {"models": [{"name": "a:latest", "digest": "sha256:a", "size": 0}]}
    b_resp = {"models": []}
    seq = [a_resp, b_resp]

    def fake_get(*args, **kwargs):
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        resp.json.return_value = seq.pop(0)
        return resp

    with patch("httpx.Client") as MockClient:
        ctx = MockClient.return_value.__enter__.return_value
        ctx.get.side_effect = fake_get
        result = runner.invoke(cli_mod.app, ["diff", "localhost", "http://10.0.0.5:11434"])
    assert result.exit_code == 1
    assert "a:latest" in result.stdout
