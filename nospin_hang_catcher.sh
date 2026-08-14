#!/usr/bin/env bash
# Reproduce the NOSPIN=1 hang (sweep config) and capture py-spy stacks.
# Runs the server as a CHILD (no setsid) so py-spy from this script's
# process tree satisfies yama ptrace_scope=1 (ancestor rule).
set -u
ROOT=/root/paddlejob/inference-public/mayongqiang/sglang_dwdp
VENV=/root/paddlejob/inference-public/mayongqiang/.venv_sglang_dwdp/bin/activate
MODEL=/root/paddlejob/inference-public/Models/DeepSeek-V4-Flash-FP8/
ATTEMPTS="${ATTEMPTS:-5}"
READY_BUDGET="${READY_BUDGET:-300}"
BURST_SECS="${BURST_SECS:-900}"
TS=$(date +%H%M%S)
BASE="$ROOT/logs/nospin_hang_$TS"
mkdir -p "$BASE"

source "$VENV"
export PYTHONPATH=$ROOT/python
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export FLASHINFER_DISABLE_VERSION_CHECK=1
export SGLANG_DWDP_PUSH_NOSPIN=1
export SGLANG_DWDP_PUSH_RUNWAY=2
export SGLANG_DWDP_PUSH_NOSPIN_DEBUG=1

dump_stacks() {
  local out="$1"
  echo "== dumping stacks to $out" | tee -a "$BASE/catcher.log"
  nvidia-smi > "$out/nvidia_smi.txt" 2>&1
  # faulthandler is registered on SIGUSR1 (debug-gated in DwdpManager);
  # dumps all-thread Python stacks to stderr (-> server.log), non-fatal.
  for pid in $(pgrep -f "sglang::scheduler"); do
    kill -USR1 "$pid" 2>/dev/null
  done
  sleep 5
}

kill_all() {
  pkill -9 -f "sglang[.]launch_server" 2>/dev/null
  pkill -9 -f "sglang[:][:]" 2>/dev/null
  sleep 8
}

client_burst() {
  # Concurrent small generates, mimicking concurrent warmup/ramp forwards.
  local conc="$1" rounds="$2"
  python - "$conc" "$rounds" <<'PY'
import concurrent.futures, json, sys, urllib.request
conc, rounds = int(sys.argv[1]), int(sys.argv[2])
def one(i):
    body = {"text": "The quick brown fox " + str(i), "sampling_params": {"max_new_tokens": 8, "temperature": 0}}
    req = urllib.request.Request("http://127.0.0.1:30000/generate",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        r.read()
for r in range(rounds):
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        list(ex.map(one, range(conc)))
    print(f"burst round {r} conc={conc} ok", flush=True)
PY
}

for a in $(seq 1 "$ATTEMPTS"); do
  OUT="$BASE/attempt$a"
  mkdir -p "$OUT"
  kill_all
  echo "=== attempt $a -> $OUT" | tee -a "$BASE/catcher.log"
  python -m sglang.launch_server --tp 4 --dwdp-size 4 --dwdp-transfer-mode push \
    --chunked-prefill-size 16384 --context-length 262144 \
    --enable-cache-report --enable-metrics \
    --max-running-requests 256 --cuda-graph-backend-prefill=disabled \
    --host 0.0.0.0 --port 30000 --nccl-port 18007 \
    --model "$MODEL" > "$OUT/server.log" 2>&1 &
  SRV=$!

  ready=0
  for i in $(seq 1 "$READY_BUDGET"); do
    if grep -q "fired up and ready to roll" "$OUT/server.log" 2>/dev/null; then ready=1; break; fi
    if ! kill -0 "$SRV" 2>/dev/null; then break; fi
    sleep 1
  done

  if [ "$ready" != 1 ]; then
    if kill -0 "$SRV" 2>/dev/null; then
      echo "STARTUP HANG at attempt $a" | tee -a "$BASE/catcher.log"
      dump_stacks "$OUT"
      kill_all
      echo "HANG_CAPTURED startup attempt=$a" | tee -a "$BASE/catcher.log"
      exit 0
    fi
    echo "server died (not hang) attempt $a" | tee -a "$BASE/catcher.log"
    continue
  fi
  echo "ready at attempt $a; starting client bursts" | tee -a "$BASE/catcher.log"

  ( client_burst 4 5; client_burst 16 5; client_burst 32 5; client_burst 64 5 ) \
      > "$OUT/burst.log" 2>&1 &
  BURST=$!
  hang=0
  for i in $(seq 1 "$BURST_SECS"); do
    if ! kill -0 "$BURST" 2>/dev/null; then break; fi
    # stall: burst log silent for >60s while burst still running
    if [ "$i" -gt 60 ]; then
      last=$(stat -c %Y "$OUT/burst.log")
      now=$(date +%s)
      if [ $((now - last)) -gt 60 ]; then hang=1; break; fi
    fi
    sleep 1
  done
  if [ "$hang" = 1 ]; then
    echo "LOAD HANG at attempt $a" | tee -a "$BASE/catcher.log"
    dump_stacks "$OUT"
    kill -9 "$BURST" 2>/dev/null
    kill_all
    echo "HANG_CAPTURED load attempt=$a" | tee -a "$BASE/catcher.log"
    exit 0
  fi
  wait "$BURST" 2>/dev/null
  burst_rc=$?
  if [ "$burst_rc" != 0 ]; then
    # Client crashed (e.g. request timeout): the server is stalled even though
    # the burst process exited -- treat as hang, stacks are still live.
    echo "LOAD HANG (client rc=$burst_rc) at attempt $a" | tee -a "$BASE/catcher.log"
    dump_stacks "$OUT"
    kill_all
    echo "HANG_CAPTURED load attempt=$a" | tee -a "$BASE/catcher.log"
    exit 0
  fi
  echo "attempt $a survived bursts" | tee -a "$BASE/catcher.log"
  kill_all
done
echo "NO_HANG after $ATTEMPTS attempts" | tee -a "$BASE/catcher.log"
