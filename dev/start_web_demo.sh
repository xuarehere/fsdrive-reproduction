#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${FSDRIVE_PYTHON:-python3}"
PORT="${FSDRIVE_PORT:-8791}"
HOST="${FSDRIVE_HOST:-0.0.0.0}"
ADAPTER="${FSDRIVE_ADAPTER:-p4}"
LOG_FILE="${REPO_ROOT}/dev/web_demo_${PORT}.log"
PID_FILE="${REPO_ROOT}/dev/web_demo_${PORT}.pid"

export HF_HOME="${REPO_ROOT}/hf_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

find_pid() {
  if [[ -f "${PID_FILE}" ]]; then
    local p
    p="$(cat "${PID_FILE}" 2>/dev/null || true)"
    if [[ -n "${p}" ]] && kill -0 "${p}" 2>/dev/null; then
      echo "${p}"
      return 0
    fi
  fi
  pgrep -f "dev/web_demo_server\.py.*--port ${PORT}" | head -n 1 || true
}

get_lan_ip() {
  hostname -I 2>/dev/null | awk '{print $1}' || echo "127.0.0.1"
}

print_urls() {
  local ip
  ip="$(get_lan_ip)"
  echo "================================================================"
  echo "驭境 · DriveScape Studio 已运行 (Engine: ${ADAPTER}, Port: ${PORT})"
  echo "  本机浏览器访问 : http://127.0.0.1:${PORT}"
  echo "  同局域网工作站 : http://${ip}:${PORT}"
  echo "  跨网段 SSH 隧道: ssh -N -L ${PORT}:127.0.0.1:${PORT} ${USER}@${ip}"
  echo "                   随后在自己电脑打开 http://127.0.0.1:${PORT}"
  echo "  运行日志       : ${LOG_FILE}"
  echo "================================================================"
}

cmd="${1:-start}"

case "${cmd}" in
  start)
    existing="$(find_pid)"
    if [[ -n "${existing}" ]]; then
      echo "[info] 服务已在运行中 (PID=${existing})"
      print_urls
      exit 0
    fi
    echo "[start] 正在后台启动 FSDrive HTTP 展示服务 (首次加载约需 8~10 秒)..."
    if command -v setsid >/dev/null 2>&1; then
      setsid nohup "${PYTHON_BIN}" "${REPO_ROOT}/dev/web_demo_server.py" \
        --host "${HOST}" --port "${PORT}" --adapter "${ADAPTER}" \
        > "${LOG_FILE}" 2>&1 < /dev/null &
    else
      nohup "${PYTHON_BIN}" "${REPO_ROOT}/dev/web_demo_server.py" \
        --host "${HOST}" --port "${PORT}" --adapter "${ADAPTER}" \
        > "${LOG_FILE}" 2>&1 < /dev/null &
    fi
    new_pid=$!
    echo "${new_pid}" > "${PID_FILE}"

    for _ in $(seq 1 40); do
      if curl -sf "http://127.0.0.1:${PORT}/api/health" >/dev/null 2>&1; then
        print_urls
        exit 0
      fi
      if ! kill -0 "${new_pid}" 2>/dev/null; then
        echo "[error] 进程启动失败，最近日志："
        tail -n 30 "${LOG_FILE}" || true
        exit 1
      fi
      sleep 1
    done
    echo "[warn] 等待健康检查超时，请检查日志: ${LOG_FILE}"
    exit 1
    ;;

  stop)
    existing="$(find_pid)"
    if [[ -z "${existing}" ]]; then
      echo "[info] 未检测到运行中的服务 (Port ${PORT})"
      rm -f "${PID_FILE}"
      exit 0
    fi
    kill "${existing}" 2>/dev/null || true
    sleep 1
    if kill -0 "${existing}" 2>/dev/null; then
      kill -9 "${existing}" 2>/dev/null || true
    fi
    rm -f "${PID_FILE}"
    echo "[ok] 已停止服务 (PID=${existing})"
    ;;

  restart)
    "${0}" stop
    "${0}" start
    ;;

  status)
    existing="$(find_pid)"
    if [[ -n "${existing}" ]]; then
      echo "[status] 运行中 (PID=${existing})"
      curl -sf "http://127.0.0.1:${PORT}/api/health" && echo ""
      print_urls
    else
      echo "[status] 未运行 (Port ${PORT})"
      exit 1
    fi
    ;;

  logs)
    tail -n 50 -f "${LOG_FILE}"
    ;;

  *)
    echo "用法: bash dev/start_web_demo.sh [start|stop|restart|status|logs]"
    exit 2
    ;;
esac
