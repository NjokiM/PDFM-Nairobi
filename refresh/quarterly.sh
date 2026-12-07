#!/usr/bin/env bash
# Quarterly data refresh + fact-check gate.
#
#   ./refresh/quarterly.sh            # probe sources, write report, no downloads
#   ./refresh/quarterly.sh --refresh  # also re-download what changed, then re-run
#
# Exit codes (refresh.run decides; this wrapper only propagates them):
#   0  every source reachable and every integrity check passed
#   1  sources unreachable, or a check needs a human decision (drift/break)
#   2  a BREAK: a published number no longer reconciles with the repository
#
# The gate: nothing gets pushed when the exit code is not 0. A BREAK means the
# headline figures in the app no longer match the data behind them, and shipping
# that silently is exactly the failure mode this module exists to prevent.

set -uo pipefail

cd "$(dirname "$0")/.." || exit 2

PY=""
if [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="python3"
else
  echo "quarterly.sh: no python interpreter found" >&2
  exit 2
fi

echo "== quarterly refresh: $(date -u +%Y-%m-%dT%H:%MZ) =="
echo "   python: $PY"

"$PY" -m refresh.run "$@"
rc=$?

echo
case "$rc" in
  0) echo "RESULT: ALL CLEAR - safe to commit the new report and update the webapp." ;;
  1) echo "RESULT: NEEDS REVIEW - read analysis/refresh_reports/LATEST.md, decide per source." ;;
  2) echo "RESULT: BREAK - do NOT push. The published numbers no longer reconcile." ;;
  *) echo "RESULT: the runner itself failed (exit $rc). Nothing was verified." ;;
esac

if [ "$rc" -ne 0 ]; then
  echo "BLOCKING PUSH: exit $rc. Fix or explicitly accept the drift first." >&2
fi

exit "$rc"
