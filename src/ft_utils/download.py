"""Robust file download with a primary + backup URL and a progress bar.

The URL-selection / fallback decision is factored into :func:`select_urls` so it
can be unit-tested without performing any network I/O.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Iterable, Optional


def select_urls(primary_url: str, backup_url: Optional[str] = None) -> list[str]:
    """Return the ordered list of URLs to try.

    Pure function (no I/O) so the fallback logic is unit-testable. The primary
    URL is always tried first; the backup, if distinct and non-empty, is tried
    next.
    """
    urls = [primary_url]
    if backup_url and backup_url != primary_url:
        urls.append(backup_url)
    return urls


def _format_size(num_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024 or unit == "GB":
            return f"{num_bytes:.1f}{unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f}GB"


def _make_reporthook():
    state = {"last": 0}

    def hook(block_num: int, block_size: int, total_size: int) -> None:
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100.0, downloaded * 100.0 / total_size)
            print(
                f"\r  downloading... {pct:5.1f}% "
                f"({_format_size(downloaded)}/{_format_size(total_size)})",
                end="",
                flush=True,
            )
        else:
            print(f"\r  downloading... {_format_size(downloaded)}", end="", flush=True)
        state["last"] = downloaded

    return hook


def download_file(
    primary_url: str,
    dest_path: str | Path,
    backup_url: Optional[str] = None,
    overwrite: bool = False,
) -> Path:
    """Download ``primary_url`` to ``dest_path``, falling back to ``backup_url``.

    Returns the destination :class:`~pathlib.Path`. Skips the download if the
    file already exists and ``overwrite`` is False.
    """
    dest = Path(dest_path)
    if dest.exists() and not overwrite:
        print(f"  {dest} already exists; skipping download.")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    for url in select_urls(primary_url, backup_url):
        try:
            print(f"Fetching {url}")
            urllib.request.urlretrieve(url, dest, _make_reporthook())
            print()  # newline after progress bar
            return dest
        except Exception as exc:  # noqa: BLE001 - report and try next URL
            print(f"\n  failed: {exc}")
            errors.append(f"{url}: {exc}")

    raise RuntimeError(
        "All download URLs failed:\n  " + "\n  ".join(errors)
    )


def first_existing(paths: Iterable[str | Path]) -> Optional[Path]:
    """Return the first path that exists, or None."""
    for p in paths:
        pp = Path(p)
        if pp.exists():
            return pp
    return None
