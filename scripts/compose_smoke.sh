#!/usr/bin/env bash
# End-to-end check of the compose stack, from whatever checkout it runs in:
# build the image (the data stage pulls the corpus and index from the public
# DVC remote), start it, and probe the API contract.
#
#   scripts/compose_smoke.sh            # leaves nothing running
#   KEEP_UP=1 scripts/compose_smoke.sh  # leave the stack up afterwards
set -euo pipefail

cd "$(dirname "$0")/.."
PORT="${API_PORT:-8000}"
# python3 on Linux/macOS; on Windows Git Bash `python3` may be a Store stub.
if python3 -c "" >/dev/null 2>&1; then PY=python3; else PY=python; fi
TMP="$(mktemp -d)"
BASE="http://localhost:${PORT}"

cleanup() {
  if [ "${KEEP_UP:-0}" != "1" ]; then
    docker compose down --remove-orphans >/dev/null 2>&1 || true
  fi
  rm -rf "$TMP"
}
trap cleanup EXIT

fail() { echo "FAIL: $*" >&2; docker compose logs api | tail -40 >&2; exit 1; }

echo "==> docker compose up --build --wait"
docker compose up -d --build --wait --wait-timeout 180 || fail "stack did not become healthy"

echo "==> GET /health"
health="$(curl -sf "${BASE}/health")" || fail "/health unreachable"
echo "    ${health}"
$PY - "$health" <<'PY' || fail "/health is not healthy with documents"
import json, sys
d = json.loads(sys.argv[1])
assert d["status"] == "healthy", d
assert d["documents_indexed"] > 0, d
PY

echo "==> POST /ask with a blank question -> 422"
code="$(curl -s -o /dev/null -w '%{http_code}' -X POST "${BASE}/ask" \
  -H 'content-type: application/json' -d '{"question":"   "}')"
[ "$code" = "422" ] || fail "blank question returned ${code}, expected 422"

llm="$($PY -c 'import json,sys; print(json.loads(sys.argv[1])["llm_configured"])' "$health")"
echo "==> POST /ask with a real question (llm_configured=${llm})"
code="$(curl -s -o "$TMP/ask.json" -w '%{http_code}' -X POST "${BASE}/ask" \
  -H 'content-type: application/json' -d '{"question":"What does the guide say about charging?"}')"
if [ "$llm" = "True" ]; then
  [ "$code" = "200" ] || fail "/ask returned ${code}: $(cat "$TMP/ask.json")"
  $PY -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["answer"], d; print("    sources:", d["sources"])' "$TMP/ask.json"
else
  [ "$code" = "503" ] || fail "/ask without a key returned ${code}, expected 503"
  echo "    503 as expected: no OPENAI_API_KEY in .env"
fi

echo "OK: compose stack is healthy and the API contract holds."
