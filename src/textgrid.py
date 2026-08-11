"""Parse Praat TextGrid files for interval annotations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Interval:
    xmin: float
    xmax: float
    text: str

    @property
    def duration(self) -> float:
        return self.xmax - self.xmin


_FLOAT = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def _read_textgrid_text(path: Path) -> str:
    """Read TextGrid text, supporting UTF-8 and UTF-16 (common Praat exports)."""
    raw = path.read_bytes()
    if raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16-be")
    if raw.startswith(b"\xff\xfe"):
        return raw.decode("utf-16-le")
    # UTF-8 BOM or plain text
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig")
    return raw.decode("utf-8", errors="replace")


def parse_textgrid(path: str | Path, tier_name: str | None = "union") -> list[Interval]:
    """
    Parse interval tiers from a TextGrid.

    Prefer ``tier_name`` when present (default: ``union``).
    If that tier is missing, fall back to all IntervalTier.
    """
    path = Path(path)
    content = _read_textgrid_text(path)

    # Split on item blocks; first chunk is header.
    blocks = re.split(r"\n\s*item\s*\[\d+\]\s*:\s*\n", content)[1:]
    selected: list[Interval] = []
    fallback: list[Interval] = []

    for block in blocks:
        class_match = re.search(r'class\s*=\s*"([^"]+)"', block)
        name_match = re.search(r'name\s*=\s*"([^"]+)"', block)
        if not class_match or class_match.group(1) != "IntervalTier":
            continue

        name = name_match.group(1) if name_match else ""
        intervals = _parse_intervals(block)
        fallback.extend(intervals)
        if tier_name is None or name == tier_name:
            selected.extend(intervals)

    return selected if selected else fallback


def _parse_intervals(block: str) -> list[Interval]:
    pattern = re.compile(
        rf"intervals\s*\[\d+\]\s*:\s*"
        rf"xmin\s*=\s*({_FLOAT})\s*"
        rf"xmax\s*=\s*({_FLOAT})\s*"
        rf'text\s*=\s*"(.*?)"',
        re.DOTALL,
    )
    intervals: list[Interval] = []
    for xmin_s, xmax_s, text in pattern.findall(block):
        intervals.append(
            Interval(xmin=float(xmin_s), xmax=float(xmax_s), text=text.strip())
        )
    return intervals


def patient_intervals(
    path: str | Path,
    tier_name: str | None = "union",
    prefix: str = "/",
) -> list[Interval]:
    """
    Return intervals whose labels start with ``prefix`` (patient tokens).

    Prefer ``tier_name`` (default ``union``). If that tier has no matching
    intervals, fall back to any IntervalTier that contains them.
    """
    preferred = [
        iv
        for iv in parse_textgrid(path, tier_name=tier_name)
        if iv.text.startswith(prefix) and iv.duration > 0
    ]
    if preferred or tier_name is None:
        return preferred

    return [
        iv
        for iv in parse_textgrid(path, tier_name=None)
        if iv.text.startswith(prefix) and iv.duration > 0
    ]


def sanitize_token(token: str) -> str:
    """Turn ``/see/-f`` into a filesystem-safe token like ``see-f``."""
    cleaned = token.strip()
    if cleaned.startswith("/"):
        cleaned = cleaned[1:]
    cleaned = cleaned.replace("/", "-")
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", cleaned)
    return cleaned.strip("_-") or "token"
