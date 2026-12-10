#!/bin/bash
# package.sh <design> : assemble the hand-over package <design>/ (see scripts/package.py).
exec python3 "$(dirname "${BASH_SOURCE[0]}")/package.py" "$@"
