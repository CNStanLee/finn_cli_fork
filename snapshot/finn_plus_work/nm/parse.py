"""Collect the synthesis results of prototype configurations.

usage: parse.py <config dir>...   -- prints one JSON line per configuration with results
"""
import re
import sys
import json
from pathlib import Path


def result(d):
    d = Path(d)
    if not (d / "util.rpt").exists() or not (d / "wns.txt").exists():
        return None
    text = (d / "util.rpt").read_text()

    def row(name):
        m = re.search(r"\|\s*" + re.escape(name) + r"\s*\|\s*([\d.]+)\s*\|", text)
        return float(m.group(1)) if m else 0.0

    cfg = json.loads((d / "config.json").read_text())
    wns = float((d / "wns.txt").read_text().strip())
    cfg.update(
        name=d.name, LUT=int(row("CLB LUTs")), LUT_logic=int(row("LUT as Logic")),
        LUTRAM=int(row("LUT as Memory")), FF=int(row("CLB Registers")),
        B18=int(2 * row("RAMB36/FIFO*") + row("RAMB18")), DSP=int(row("DSPs")),
        fmax=round(1000 / (5.0 - wns)),
    )
    return cfg


if __name__ == "__main__":
    for d in sys.argv[1:]:
        r = result(d)
        if r:
            print(json.dumps(r))
