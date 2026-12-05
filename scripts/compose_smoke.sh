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
BASE="http://localhost:${PORT}"

cleanup() {
  if [ "${KEEP_UP:-0}" != "1" ]; then
    docker compose down --remove-orphans >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

fail() { echo "FAIL: $*" >&2; docker compose logs api | tail -40 >&2; exit 1; }

echo "==> docker compose up --build --wait"
docker compose up -d --build --wait --wait-timeout 180 || fail "stack did not become healthy"

echo "==> GET /health"
health="$(curl -sf "${BASE}/health")" || fail "/health unreachable"
echo "    ${health}"
python3 - "$health" <<'PY' || fail "/health is not healthy with documents"
import json, sys
d = json.loads(sys.argv[1])
assert d["status"] == "healthy", d
assert d["documents_indexed"] > 0, d
PY

echo "==> POST /ask with a blank question -> 422"
code="$(curl -s -o /dev/null -w '%{http_code}' -X POST "${BASE}/ask" \
  -H 'content-type: application/json' -d '{"question":"   "}')"
[ "$code" = "422" ] || fail "blank question returned ${code}, expected 422"

llm="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["llm_configured"])' "$health")"
echo "==> POST /ask with a real question (llm_configured=${llm})"
code="$(curl -s -o /tmp/ask.json -w '%{http_code}' -X POST "${BASE}/ask" \
  -H 'content-type: application/json' -d '{"question":"What does the guide say about charging?"}')"
if [ "$llm" = "True" ]; then
  [ "$code" = "200" ] || fail "/ask returned ${code}: $(cat /tmp/ask.json)"
  python3 -c 'import json; d=json.load(open("/tmp/ask.json")); assert d["answer"], d; print("    sources:", d["sources"])'
else
  [ "$code" = "503" ] || fail "/ask without a key returned ${code}, expected 503"
  echo "    503 as expected: no OPENAI_API_KEY in .env"
fi

echo "OK: compose stack is healthy and the API contract holds."
