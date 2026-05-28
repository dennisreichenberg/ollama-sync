# ollama-sync

Sync [Ollama](https://ollama.com) models and tags between multiple hosts.

Built for the case where you run Ollama in more than one place -- a workstation
and an [ionos VPS](https://www.ionos.de/), say -- and don't want to type
`ollama pull <model>` on every box.

## Why

* `ollama pull` only works against a public registry; copying a custom or
  quantised model between machines means re-downloading gigabytes per host.
* The Ollama HTTP API exposes `GET /api/tags` but no native copy command.
* Local blobs are content-addressed in `~/.ollama/models/blobs`, so we can tar
  them up, scp the archive across, and let the destination's Ollama pick the
  model up automatically.

## Install

```
pip install ollama-sync
```

Or from source:

```
git clone https://github.com/dennisreichenberg/ollama-sync.git
cd ollama-sync
pip install -e ".[dev]"
```

## Configuration

Create `~/.ollama-sync/config.yaml`:

```yaml
hosts:
  - name: local
    ollama_url: http://localhost:11434
    # models_dir defaults to ~/.ollama/models

  - name: ionos
    ollama_url: http://217.160.192.248:11434
    ssh_target: trader@217.160.192.248
    ssh_port: 22
    models_dir: /usr/share/ollama/.ollama/models
```

A config file is **optional**. Without one, every host argument is interpreted
on the fly:

| Argument             | Interpreted as                              |
|----------------------|---------------------------------------------|
| `local`, `localhost` | `http://localhost:11434`                    |
| `http://host:11434`  | direct Ollama URL                           |
| `user@host`          | SSH target (Ollama URL stays `localhost`)   |
| `vps`                | `http://vps:11434`                          |

## Usage

### diff

List the symmetric difference between two hosts' installed models.

```
ollama-sync diff local ionos
ollama-sync diff localhost http://10.0.0.5:11434
```

Exit code `1` when out of sync, `0` when both hosts match.

### push / pull

Copy a single model from one host to another. Variant b (tar + scp + blobs)
is the default; HTTP fallback is used only when neither side has SSH set up.

```
ollama-sync push llama3:8b --from local --to ionos
ollama-sync pull mistral:7b --from ionos --to local
ollama-sync push qwen2.5-coder:7b --from local --to ionos --dry-run
```

### mirror

One-way mirror -- push everything missing on B (or with a different digest) from A.

```
ollama-sync mirror local ionos
ollama-sync mirror local ionos --dry-run
```

### Example: local workstation <-> ionos VPS

```bash
# 1. See what's missing where.
ollama-sync diff local ionos

# 2. Plan the work without transferring bytes.
ollama-sync mirror local ionos --dry-run

# 3. Run the real mirror.
ollama-sync mirror local ionos

# 4. Push a single model after fine-tuning locally.
ollama-sync push myllama:finetune --from local --to ionos
```

## Conventions

* Python 3.10+.
* ASCII-only output (CP1252 safe).
* No credentials in the repo. SSH keys come from your local agent; Ollama
  URLs may be HTTP-only on private networks but should be reverse-proxied
  for anything internet-facing.
* Logs go to stderr in `time [level] logger: message` format.

## Out of scope (V2 ideas)

* Built-in scheduling -- trigger from n8n / cron instead.
* Cluster mode for more than two hosts with quorum.
* Encryption-at-rest for model blobs.

## Development

```
pip install -e ".[dev]"
pytest
```

Tests mock all Ollama HTTP calls and use a `FakeRunner` to stand in for SSH/SCP,
so they run offline and never trigger a real `ollama pull`.

## License

MIT -- see [LICENSE](./LICENSE).
