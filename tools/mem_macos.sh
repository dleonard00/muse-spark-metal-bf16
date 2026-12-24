#!/usr/bin/env bash
# Collect local (`bottom`) and remote (`mac-rank1`) Apple Silicon unified-memory
# telemetry using vm_stat, sysctl hw.memsize, sysctl vm.swapusage, ioreg AGXAccelerator,
# and active GPU process RSS. Strictly read-only on both nodes.
#
# Usage:
#   bash tools/mem_macos.sh [options]
#
# Options:
#   --json                  Output structured JSON (default)
#   --bytes                 Output single integer max_node_bytes
#   --local-only            Probe local node only (skip SSH to mac-rank1)
#   --remote HOST           Remote SSH host (default: mac-rank1)
#   --proc NAME             Process filter for active RSS (default: muse-spark-bf16)
#   --max-node-gib N        Node wired/footprint cap in GiB (default: 440)
#   --max-swap-gib N        Swap cap in GiB (default: 1)
#   --watchdog              Run memory watchdog (exit 1 if cap exceeded)
#   --oneshot               With --watchdog, check once and exit 0/1
#   --interval SEC          Poll interval in seconds for --watchdog (default: 2)
#   --pid PID               Monitor while PID is alive in --watchdog mode
#   --kill-on-exceed        Send SIGTERM to --pid if cap exceeded in --watchdog mode
#   -h, --help              Show help
set -euo pipefail

OUTPUT_MODE="json"
LOCAL_ONLY=0
REMOTE="${MEM_REMOTE-mac-rank1}"
PROC_NAME="${MEM_PROC_NAME:-muse-spark-bf16}"
SSH_TIMEOUT="${MEM_SSH_TIMEOUT:-5}"
MAX_NODE_GIB="440"
MAX_SWAP_GIB="1"
WATCHDOG=0
ONESHOT=0
INTERVAL="2"
WATCH_PID=""
KILL_ON_EXCEED=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --json)
      OUTPUT_MODE="json"
      shift
      ;;
    --bytes)
      OUTPUT_MODE="bytes"
      shift
      ;;
    --local-only)
      LOCAL_ONLY=1
      shift
      ;;
    --remote)
      REMOTE="${2:?--remote requires hostname}"
      shift 2
      ;;
    --proc)
      PROC_NAME="${2:?--proc requires process name}"
      shift 2
      ;;
    --max-node-gib)
      MAX_NODE_GIB="${2:?--max-node-gib requires number}"
      shift 2
      ;;
    --max-swap-gib)
      MAX_SWAP_GIB="${2:?--max-swap-gib requires number}"
      shift 2
      ;;
    --watchdog)
      WATCHDOG=1
      shift
      ;;
    --oneshot)
      ONESHOT=1
      shift
      ;;
    --interval)
      INTERVAL="${2:?--interval requires seconds}"
      shift 2
      ;;
    --pid)
      WATCH_PID="${2:?--pid requires pid}"
      shift 2
      ;;
    --kill-on-exceed)
      KILL_ON_EXCEED=1
      shift
      ;;
    -h|--help)
      sed -n '2,23p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

probe_node_snippet() {
  local proc_name="$1"
  cat <<'EOF'
pagesize=$(sysctl -n hw.pagesize 2>/dev/null || echo 16384)
hw_memsize=$(sysctl -n hw.memsize 2>/dev/null || echo 0)
vm_out=$(vm_stat 2>/dev/null || true)
wired_pages=$(printf '%s\n' "$vm_out" | awk -F: '/Pages wired down/{gsub(/[^0-9]/,"",$2); print $2+0; exit}')
comp_pages=$(printf '%s\n' "$vm_out" | awk -F: '/Pages occupied by compressor/{gsub(/[^0-9]/,"",$2); print $2+0; exit}')
anon_pages=$(printf '%s\n' "$vm_out" | awk -F: '/Anonymous pages/{gsub(/[^0-9]/,"",$2); print $2+0; exit}')
wired_pages=${wired_pages:-0}
comp_pages=${comp_pages:-0}
anon_pages=${anon_pages:-0}

vm_wired_bytes=$((wired_pages * pagesize))
vm_comp_bytes=$((comp_pages * pagesize))
vm_anon_bytes=$((anon_pages * pagesize))
vm_wired_comp_bytes=$((vm_wired_bytes + vm_comp_bytes))

agx_line=$(ioreg -r -c AGXAccelerator -w 0 2>/dev/null | grep '"PerformanceStatistics" =' | head -n 1 || true)
gpu_in_use_bytes=$(printf '%s\n' "$agx_line" | sed -n 's/.*"In use system memory"=\([0-9][0-9]*\).*/\1/p')
gpu_alloc_bytes=$(printf '%s\n' "$agx_line" | sed -n 's/.*"Alloc system memory"=\([0-9][0-9]*\).*/\1/p')
gpu_in_use_bytes=${gpu_in_use_bytes:-0}
gpu_alloc_bytes=${gpu_alloc_bytes:-0}

EOF
  printf 'proc_rss_kb=$(ps -axo rss=,command= 2>/dev/null | awk -v pat=%q '\''{rss=$1; $1=""; cmd=$0; if (index(cmd, pat)>0) s+=rss} END{print s+0}'\'')\n' "$proc_name"
  cat <<'EOF'
proc_rss_bytes=$((${proc_rss_kb:-0} * 1024))
gpu_procs_rss_kb=$(ps -axo rss=,command= 2>/dev/null | awk '{rss=$1; $1=""; cmd=$0; if (cmd ~ /(muse-spark-bf16|mlx-serve|mlx_vlm|muse-spark-metal|ergo-metal|omlx|llama-server|vllm)/ && cmd !~ /mem_macos\.sh/) s+=rss} END{print s+0}')
gpu_procs_rss_bytes=$((${gpu_procs_rss_kb:-0} * 1024))

swap_raw=$(sysctl -n vm.swapusage 2>/dev/null || true)
swap_used_bytes=$(printf '%s\n' "$swap_raw" | awk '{
  for (i=1; i<=NF; i++) {
    if ($i == "used" && $(i+1) == "=") {
      val=$(i+2)
      unit=substr(val, length(val), 1)
      num=substr(val, 1, length(val)-1) + 0
      if (unit=="G") printf "%.0f", num*1073741824
      else if (unit=="M") printf "%.0f", num*1048576
      else if (unit=="K") printf "%.0f", num*1024
      else printf "%.0f", val+0
      exit
    }
  }
}')
swap_total_bytes=$(printf '%s\n' "$swap_raw" | awk '{
  for (i=1; i<=NF; i++) {
    if ($i == "total" && $(i+1) == "=") {
      val=$(i+2)
      unit=substr(val, length(val), 1)
      num=substr(val, 1, length(val)-1) + 0
      if (unit=="G") printf "%.0f", num*1073741824
      else if (unit=="M") printf "%.0f", num*1048576
      else if (unit=="K") printf "%.0f", num*1024
      else printf "%.0f", val+0
      exit
    }
  }
}')
swap_used_bytes=${swap_used_bytes:-0}
swap_total_bytes=${swap_total_bytes:-0}

footprint=$vm_wired_comp_bytes
if [ "$gpu_in_use_bytes" -gt "$footprint" ]; then footprint=$gpu_in_use_bytes; fi
if [ "$proc_rss_bytes" -gt "$footprint" ]; then footprint=$proc_rss_bytes; fi

host_short=$(hostname -s 2>/dev/null || hostname)
printf '%s %s %s %s %s %s %s %s %s %s %s %s\n' \
  "$host_short" "$hw_memsize" "$footprint" "$vm_wired_bytes" "$vm_comp_bytes" "$vm_anon_bytes" \
  "$gpu_in_use_bytes" "$gpu_alloc_bytes" "$proc_rss_bytes" "$gpu_procs_rss_bytes" "$swap_used_bytes" "$swap_total_bytes"
EOF
}

collect_once() {
  local snippet
  snippet=$(probe_node_snippet "$PROC_NAME")

  local local_line
  local_line=$(bash -c "$snippet")
  read -r l_host l_memsize l_foot l_wired l_comp l_anon l_gpu_use l_gpu_alloc l_rss l_gpu_rss l_swap_used l_swap_total <<< "$local_line"

  local r_ok=0
  local r_host="${REMOTE:-none}"
  local r_memsize=0 r_foot=0 r_wired=0 r_comp=0 r_anon=0 r_gpu_use=0 r_gpu_alloc=0 r_rss=0 r_gpu_rss=0 r_swap_used=0 r_swap_total=0

  if [[ "$LOCAL_ONLY" -eq 0 && -n "$REMOTE" ]]; then
    if remote_line=$(ssh -o BatchMode=yes -o ConnectTimeout="$SSH_TIMEOUT" "$REMOTE" "bash -s" <<< "$snippet" 2>/dev/null); then
      if [[ -n "$remote_line" ]]; then
        read -r r_host r_memsize r_foot r_wired r_comp r_anon r_gpu_use r_gpu_alloc r_rss r_gpu_rss r_swap_used r_swap_total <<< "$remote_line"
        r_ok=1
      fi
    else
      echo "WARNING: mem_macos.sh could not reach remote host '$REMOTE'; reporting local node only" >&2
    fi
  fi

  local max_foot=$l_foot
  [[ "$r_foot" -gt "$max_foot" ]] && max_foot=$r_foot

  local max_wired=$l_wired
  [[ "$r_wired" -gt "$max_wired" ]] && max_wired=$r_wired

  local max_swap=$l_swap_used
  [[ "$r_swap_used" -gt "$max_swap" ]] && max_swap=$r_swap_used

  local cap_bytes
  cap_bytes=$(awk -v g="$MAX_NODE_GIB" 'BEGIN { printf "%.0f", g * 1073741824 }')
  local swap_cap_bytes
  swap_cap_bytes=$(awk -v g="$MAX_SWAP_GIB" 'BEGIN { printf "%.0f", g * 1073741824 }')

  local within_budget="true"
  if [[ "$max_foot" -gt "$cap_bytes" || "$max_swap" -ge "$swap_cap_bytes" ]]; then
    within_budget="false"
  fi

  local max_node_gib
  max_node_gib=$(awk -v b="$max_foot" 'BEGIN { printf "%.3f", b / 1073741824 }')
  local max_wired_gib
  max_wired_gib=$(awk -v b="$max_wired" 'BEGIN { printf "%.3f", b / 1073741824 }')
  local ts
  ts=$(date -u +"%Y-%m-%dT%H:%M:%SZ")

  LAST_WITHIN_BUDGET="$within_budget"
  LAST_MAX_FOOT="$max_foot"

  if [[ "$OUTPUT_MODE" == "bytes" ]]; then
    printf '%s\n' "$max_foot"
  else
    printf '{"timestamp":"%s","max_node_bytes":%s,"max_node_gib":%s,"max_node_wired_bytes":%s,"max_node_wired_gib":%s,"max_swap_used_bytes":%s,"max_node_gib_cap":%s,"max_swap_gib_cap":%s,"within_budget":%s,"nodes":[' \
      "$ts" "$max_foot" "$max_node_gib" "$max_wired" "$max_wired_gib" "$max_swap" "$MAX_NODE_GIB" "$MAX_SWAP_GIB" "$within_budget"
    printf '{"host":"%s","ok":true,"hw_memsize_bytes":%s,"footprint_bytes":%s,"vm_wired_bytes":%s,"vm_compressor_bytes":%s,"vm_anon_bytes":%s,"gpu_in_use_bytes":%s,"gpu_alloc_bytes":%s,"proc_rss_bytes":%s,"active_gpu_procs_rss_bytes":%s,"swap_used_bytes":%s,"swap_total_bytes":%s}' \
      "$l_host" "$l_memsize" "$l_foot" "$l_wired" "$l_comp" "$l_anon" "$l_gpu_use" "$l_gpu_alloc" "$l_rss" "$l_gpu_rss" "$l_swap_used" "$l_swap_total"
    if [[ "$LOCAL_ONLY" -eq 0 && -n "$REMOTE" ]]; then
      local r_ok_bool="false"
      [[ "$r_ok" -eq 1 ]] && r_ok_bool="true"
      printf ',{"host":"%s","ok":%s,"hw_memsize_bytes":%s,"footprint_bytes":%s,"vm_wired_bytes":%s,"vm_compressor_bytes":%s,"vm_anon_bytes":%s,"gpu_in_use_bytes":%s,"gpu_alloc_bytes":%s,"proc_rss_bytes":%s,"active_gpu_procs_rss_bytes":%s,"swap_used_bytes":%s,"swap_total_bytes":%s}' \
        "$r_host" "$r_ok_bool" "$r_memsize" "$r_foot" "$r_wired" "$r_comp" "$r_anon" "$r_gpu_use" "$r_gpu_alloc" "$r_rss" "$r_gpu_rss" "$r_swap_used" "$r_swap_total"
    fi
    printf ']}\n'
  fi
}

LAST_WITHIN_BUDGET="true"
LAST_MAX_FOOT="0"

if [[ "$WATCHDOG" -eq 0 ]]; then
  collect_once
  exit 0
fi

while true; do
  collect_once
  if [[ "$LAST_WITHIN_BUDGET" != "true" ]]; then
    echo "WATCHDOG VIOLATION: memory/swap cap exceeded (max_node_bytes=${LAST_MAX_FOOT}, cap_gib=${MAX_NODE_GIB})" >&2
    if [[ "$KILL_ON_EXCEED" -eq 1 && -n "$WATCH_PID" ]]; then
      kill -TERM "$WATCH_PID" 2>/dev/null || true
    fi
    exit 1
  fi
  if [[ "$ONESHOT" -eq 1 ]]; then
    exit 0
  fi
  if [[ -n "$WATCH_PID" ]] && ! kill -0 "$WATCH_PID" 2>/dev/null; then
    exit 0
  fi
  sleep "$INTERVAL"
done
