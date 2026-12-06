#!/usr/bin/env bash
# Audit exactly the resolved Python dependencies of a built image, not host tools.
set -euo pipefail
image="${1:?Usage: audit_image.sh IMAGE OUTPUT_JSON}"
output="${2:?Specify output JSON}"
mkdir -p "$(dirname "$output")"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
# The local application is not a published PyPI distribution.
docker run --rm "$image" python -m pip freeze --all --exclude paysim-fraud-detection > "$work/requirements.txt"
python -m venv "$work/auditor"
"$work/auditor/bin/python" -m pip install pip-audit
"$work/auditor/bin/python" -m pip_audit --no-deps --disable-pip --strict \
  -r "$work/requirements.txt" --format json --output "$output"
