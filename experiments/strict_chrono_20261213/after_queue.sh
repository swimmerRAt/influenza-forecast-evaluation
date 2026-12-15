#!/usr/bin/env bash
# Waits for the strict queue to finish, then runs summarize.py (detached; survives SSH logout).
cd "$(dirname "$0")"
while ! grep -q '"state": "complete"' status.json; do
  if ! pgrep -f "launch.py --slots" >/dev/null; then echo "$(date -Iseconds) launcher not running; status:"; cat status.json; exit 1; fi
  sleep 30
done
echo "$(date -Iseconds) queue complete; summarizing"
python summarize.py && echo "$(date -Iseconds) SUMMARY_DONE"
