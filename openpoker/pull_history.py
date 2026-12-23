"""Pull up to 20,000 hands of OpenPoker hand history via GET /api/me/hand-history
and save as timestamped JSONL in railway-runs/openpoker_history_YYYY-MM-DD_HHMMSS.jsonl.

Usage:
    export OPEN_POKER_API_KEY="your-key"
    uv run python openpoker/pull_history.py [MAX_HANDS]
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API_BASE = os.environ.get("OPEN_POKER_API_BASE", "https://api.openpoker.ai").rstrip("/")
PAGE_LIMIT = 200
MAX_HANDS = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
SLEEP_BETWEEN_PAGES = 2.1  # 30 req/min rate limit


def load_api_key() -> str:
    key = os.environ.get("OPEN_POKER_API_KEY", "").strip()
    if key:
        return key
    # Fallback: read from gitignored run.sh if present
    run_sh = Path(__file__).resolve().parent.parent / "run.sh"
    if run_sh.exists():
        txt = run_sh.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r'OPEN_POKER_API_KEY\s*=\s*["\']?([^"\'\s]+)["\']?', txt)
        if m:
            return m.group(1).strip()
    return ""


def fetch_page(api_key: str, limit: int, offset: int) -> list | dict:
    url = f"{API_BASE}/api/me/hand-history?{urllib.parse.urlencode({'limit': limit, 'offset': offset})}"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "User-Agent": "openpoker-client/1.0",
        },
    )
    while True:
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                retry = float(e.headers.get("Retry-After") or 5.0)
                print(f"Rate limited (429), sleeping {retry:.1f}s...", flush=True)
                time.sleep(retry + 0.5)
                continue
            body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {e.code} at offset={offset}: {body[:300]}") from e


def extract_items(payload: list | dict) -> list[dict]:
    if isinstance(payload, list):
        return payload
    for key in ("hands", "items", "data", "results", "history"):
        if isinstance(payload.get(key), list):
            return payload[key]
    return []


def main() -> None:
    api_key = load_api_key()
    if not api_key:
        print("Error: set OPEN_POKER_API_KEY environment variable first.", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(__file__).resolve().parent.parent / "railway-runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    out_path = out_dir / f"openpoker_history_{ts}.jsonl"

    total = 0
    offset = 0
    print(f"Pulling up to {MAX_HANDS} hands -> {out_path}", flush=True)

    with out_path.open("w", encoding="utf-8") as f:
        while total < MAX_HANDS:
            limit = min(PAGE_LIMIT, MAX_HANDS - total)
            payload = fetch_page(api_key, limit, offset)
            items = extract_items(payload)
            if not items:
                break
            for item in items:
                f.write(json.dumps(item) + "\n")
            f.flush()
            total += len(items)
            offset += len(items)
            print(f"  fetched {total} hands (last page={len(items)})", flush=True)
            if len(items) < limit:
                break
            time.sleep(SLEEP_BETWEEN_PAGES)

    print(f"Done! Saved {total} hands to {out_path}", flush=True)


if __name__ == "__main__":
    main()
