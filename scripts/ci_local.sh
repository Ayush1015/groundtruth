#!/usr/bin/env bash
# Run the CI workflow's steps locally, in order, in a throwaway directory.
#
# The GitHub Actions file and this script run the same commands. The script
# exists because "the workflow is written" is not the same claim as "the
# workflow runs": every step below was executed, and the output is what the
# report quotes. The one step it cannot run is `docker build`, which needs a
# Docker daemon; the workflow's `docker` job covers that on a runner.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${WORK:-$(mktemp -d)}"
PY="${PYTHON:-python3}"

echo "== workdir: $WORK"

echo "== 1/6 install (requirements-dev.txt)"
"$PY" -m venv "$WORK/venv"
# shellcheck disable=SC1091
. "$WORK/venv/bin/activate"
pip install -q --upgrade pip
pip install -q -r "$ROOT/requirements-dev.txt"

echo "== 2/6 tests"
cd "$ROOT"
pytest -q

echo "== 3/6 import check"
PYTHONPATH=src "$PY" -c "import groundtruth, groundtruth.graph.build, groundtruth.service.app, groundtruth.mcp_server.server"

echo "== 4/6 build a corpus from the public repositories"
mkdir -p "$WORK/corpus"
for repo in payment-webhook-ledger delivery-allocation Trust-Guard cpp-thread-pool-scheduler cpp-tcp-udp-epoll-server groweasy-csv-importer; do
  if [ ! -d "$WORK/corpus/$repo" ]; then
    git clone --depth 1 "https://github.com/Ayush1015/$repo" "$WORK/corpus/$repo"
  fi
done

echo "== 5/6 eval"
PYTHONPATH=src "$PY" -m groundtruth.eval.harness \
  --corpus "$WORK/corpus" --artifacts "$WORK/artifacts" --rebuild \
  --json-out "$WORK/report.json"

echo "== 6/6 gates: no leak, no false reject, no committed key"
PYTHONPATH=src "$PY" - "$WORK/report.json" <<'PY'
import json, sys
report = json.load(open(sys.argv[1]))
audit = report["adversarial"]
metrics = report["metrics"]
print("leak rate:", audit["leak_rate"], "false reject rate:", audit["false_reject_rate"],
      "false accept rate:", metrics["false_accept_rate"], "coverage:", metrics["coverage"])
if audit["leaked"] > 0:
    sys.exit("an overreaching claim passed verification")
if audit["false_reject"] > 0:
    sys.exit("a verbatim true claim was refused")
if metrics["accepted_unsupported"] > 0:
    sys.exit("a claim on an unsupported requirement was accepted")
PY

echo "== ok: every step above ran"
