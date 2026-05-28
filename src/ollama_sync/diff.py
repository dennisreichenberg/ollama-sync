"""Diff two Ollama hosts' installed model:tag sets."""

from __future__ import annotations

from dataclasses import dataclass

from .client import RemoteModel


@dataclass(frozen=True)
class DiffResult:
    """Symmetric difference between two hosts' model inventories.

    ``only_in_a`` / ``only_in_b`` carry ``model:tag`` strings ordered alphabetically.
    ``in_both`` carries entries that are present on both sides; mismatching digests
    are reported in ``digest_mismatch`` (same name, different content).
    """

    only_in_a: list[str]
    only_in_b: list[str]
    in_both: list[str]
    digest_mismatch: list[str]

    @property
    def is_in_sync(self) -> bool:
        return not (self.only_in_a or self.only_in_b or self.digest_mismatch)


def compute(a: list[RemoteModel], b: list[RemoteModel]) -> DiffResult:
    a_by = {m.name: m for m in a}
    b_by = {m.name: m for m in b}
    a_names = set(a_by)
    b_names = set(b_by)

    only_a = sorted(a_names - b_names)
    only_b = sorted(b_names - a_names)
    both = sorted(a_names & b_names)
    mismatched = sorted(
        name for name in both
        if a_by[name].digest and b_by[name].digest and a_by[name].digest != b_by[name].digest
    )
    return DiffResult(
        only_in_a=only_a,
        only_in_b=only_b,
        in_both=both,
        digest_mismatch=mismatched,
    )
