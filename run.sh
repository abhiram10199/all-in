#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
exec uv run --env-file secrets.txt --with websockets python openpoker/client.py
