#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

export DATABASE_BACKEND="${DATABASE_BACKEND:-sqlite}"
export SQLITE_PATH="${SQLITE_PATH:-data/study_live.sqlite3}"
export EMBEDDINGS_BACKEND="${EMBEDDINGS_BACKEND:-bge}"
export HYBRID_ALPHA="${HYBRID_ALPHA:-1.0}"
export SEED_DEMO_TICKETS="false"

BACKEND_PORT="${BACKEND_PORT:-8010}"
FRONTEND_PORT="${FRONTEND_PORT:-4173}"

if [ "${1:-}" = "--build" ] || [ ! -f frontend/dist/index.html ]; then
  echo "Building frontend production bundle..."
  (cd frontend && npm run build)
fi

API_PID=""
UI_PID=""

cleanup() {
  echo ""
  echo "Shutting down study server..."
  if [ -n "$UI_PID" ] && kill -0 "$UI_PID" 2>/dev/null; then
    kill "$UI_PID" 2>/dev/null || true
  fi
  if [ -n "$API_PID" ] && kill -0 "$API_PID" 2>/dev/null; then
    kill "$API_PID" 2>/dev/null || true
  fi
  wait 2>/dev/null || true
}

trap cleanup EXIT INT TERM

echo "Starting FastAPI backend on 127.0.0.1:${BACKEND_PORT} (SQLite: ${SQLITE_PATH}, Embeddings: ${EMBEDDINGS_BACKEND})..."
uv run uvicorn complaint_router.api:app --host 127.0.0.1 --port "${BACKEND_PORT}" &
API_PID=$!

echo "Waiting for backend /health (warming BGE-small index)..."
for _ in $(seq 1 45); do
  if curl -fsS "http://127.0.0.1:${BACKEND_PORT}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

echo "Starting Vite preview on 127.0.0.1:${FRONTEND_PORT} (proxying /api -> :${BACKEND_PORT})..."
(
  cd frontend
  VITE_PROXY_TARGET="http://127.0.0.1:${BACKEND_PORT}" \
    npm run preview -- --host 127.0.0.1 --port "${FRONTEND_PORT}"
) &
UI_PID=$!

sleep 2
echo ""
echo "================================================================"
echo " Complaint Router Study & Blind Grading Server READY"
echo "================================================================"
echo " Local URL:          http://127.0.0.1:${FRONTEND_PORT}/study"
echo " Blind Reply Grader: http://127.0.0.1:${FRONTEND_PORT}/grade"
echo " Twitter Annotator:  http://127.0.0.1:${FRONTEND_PORT}/grade?tab=twitter"
echo " Admin Progress:     http://127.0.0.1:${FRONTEND_PORT}/api/study/admin/summary"
echo ""
echo " To expose securely to classmates over HTTPS, run in another shell:"
echo "   tailscale funnel ${FRONTEND_PORT}"
echo "================================================================"
echo "Press Ctrl+C to stop both services."

wait
