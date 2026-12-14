"""Download LEGI archives from the DILA open-data server.

* `Freemium_legi_global_<YYYYMMDD-HHMMSS>.tar.gz` — full snapshot (several GB, published periodically)
* `LEGI_<YYYYMMDD-HHMMSS>.tar.gz`                 — daily incremental updates since the snapshot

Source: https://echanges.dila.gouv.fr/OPENDATA/LEGI/  (Licence Ouverte / Etalab 2.0)
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import httpx
from tqdm import tqdm

log = logging.getLogger(__name__)

GLOBAL_RE = re.compile(r'href="(Freemium_legi_global_(\d{8}-\d{6})\.tar\.gz)"')
DAILY_RE = re.compile(r'href="(LEGI_(\d{8}-\d{6})\.tar\.gz)"')


def list_archives(base_url: str) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return ([(global_file, ts)], [(daily_file, ts)]) sorted by timestamp."""
    html = httpx.get(base_url, timeout=60, follow_redirects=True).text
    globals_ = sorted(set(GLOBAL_RE.findall(html)), key=lambda x: x[1])
    dailies = sorted(set(DAILY_RE.findall(html)), key=lambda x: x[1])
    return globals_, dailies


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        log.info("Already downloaded: %s", dest)
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    with httpx.stream("GET", url, timeout=None, follow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0)) or None
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)
    return dest


def download_latest_global(base_url: str, raw_dir: Path) -> tuple[Path, str]:
    globals_, _ = list_archives(base_url)
    if not globals_:
        raise RuntimeError(f"No Freemium_legi_global archive found at {base_url}")
    name, ts = globals_[-1]
    return download_file(base_url + name, raw_dir / name), ts


def dailies_after(base_url: str, ts: str) -> list[tuple[str, str]]:
    _, dailies = list_archives(base_url)
    return [(n, t) for n, t in dailies if t > ts]


# --- update state (which archive was applied last) ---------------------------------------------


def load_state(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2))
