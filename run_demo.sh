#!/usr/bin/env bash
# Start the WasteSort demo on the Pi. Extra options are passed through, e.g.:
#   ./run_demo.sh --auto
#   ./run_demo.sh --review-rule compost
cd "$(dirname "$0")" || exit 1
source venv/bin/activate 2>/dev/null || source .venv/bin/activate 2>/dev/null
export DISPLAY="${DISPLAY:-:0}"
exec python ml/pi_demo.py --checkpoint models/best.pt "$@"
