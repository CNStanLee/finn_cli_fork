#!/bin/bash
# Holds the timing reruns (blockers.txt lists this scope) until the fine-tuned RadioML 1:4 build has a result,
# so that the Table II timing builds run alone. Stop the scope timing-gate by name to release them.
until [ -f /mnt/data6/finn_plus_work/pareto/rml/build_1of4_ft/result.txt ]; do sleep 120; done
