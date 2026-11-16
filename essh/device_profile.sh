#!/bin/bash
_dp_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
_dp_py=${PYTHON:-$(command -v python3 || command -v python)}
_dp_opts=(); while [ $# -gt 0 ]; do case "$1" in --) shift; break;; *) _dp_opts+=("$1"); shift;; esac; done
if [ "${DEVPROF_DRYRUN:-0}" = "1" ]; then
  echo "[device_profile] DRY RUN (DEVPROF_DRYRUN=1): resolved profile, nothing launched"
  PYTHONNOUSERSITE=1 "$_dp_py" -s "$_dp_dir/device_profile.py" show ${_dp_opts[@]+"${_dp_opts[@]}"} -- "$@"
  exit 0
fi
_dp_out=$(PYTHONNOUSERSITE=1 "$_dp_py" -s "$_dp_dir/device_profile.py" shell ${_dp_opts[@]+"${_dp_opts[@]}"} -- "$@") \
  || { echo "[device_profile] FAILED to resolve the device profile; refusing to launch with code-default kernel knobs" >&2; exit 1; }
eval "$_dp_out"
if [ -n "${DEVPROF_SDPA_SHIM:-}" ]; then
  case ":${PYTHONPATH:-}:" in *":$DEVPROF_SDPA_SHIM:"*) ;; *) export PYTHONPATH="$DEVPROF_SDPA_SHIM${PYTHONPATH:+:$PYTHONPATH}";; esac
fi
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$DEVPROF_INDUCTOR_CACHE}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$DEVPROF_TRITON_CACHE}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" 2>/dev/null || true
if [ "${DEVPROF_CACHE_CLEANUP:-0}" = "1" ] && [ "${DEVPROF_NO_TRAP:-0}" != "1" ]; then
  trap 'rm -rf "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"' EXIT
fi
export PYTHONNOUSERSITE=1
echo "$DEVPROF_SUMMARY"
unset _dp_dir _dp_py _dp_opts _dp_out
