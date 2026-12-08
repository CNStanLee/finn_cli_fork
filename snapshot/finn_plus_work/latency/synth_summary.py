"""Utilisation and timing of the out-of-context implementations. usage: synth_summary.py DIR..."""
import re
import sys
from pathlib import Path

for d in sys.argv[1:]:
    d = Path(d)
    if not (d / "wns.txt").exists():
        print(d.name, "no result")
        continue
    text = (d / "util.rpt").read_text()

    def row(name):
        m = re.search(r"\|\s*" + re.escape(name) + r"\s*\|\s*([\d.]+)\s*\|", text)
        return float(m.group(1)) if m else 0.0

    wns = float((d / "wns.txt").read_text().strip())
    per = float((d / "period.txt").read_text()) if (d / "period.txt").exists() else 5.0
    print(f"{d.name:28s} LUT {int(row('CLB LUTs')):6d} (logic {int(row('LUT as Logic'))}, mem {int(row('LUT as Memory'))})"
          f"  FF {int(row('CLB Registers')):6d}  B18 {int(2 * row('RAMB36/FIFO*') + row('RAMB18'))}  DSP {int(row('DSPs'))}"
          f"  clk {per} ns  WNS {wns:+.3f} ns  fmax {1000 / (per - wns):.0f} MHz")
