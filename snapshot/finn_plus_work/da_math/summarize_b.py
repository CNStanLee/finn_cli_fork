"""Table of the B implementations: solver cost, bit-exact check, LUT/FF/CARRY8, timing.

usage: summarize_b.py [DIR]   (DIR = out/synth_B; writes summary.json there)
"""
import json
import re
import sys
from pathlib import Path

base = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "out" / "synth_B")
rows = []
for d in ("L0_off", "L0_default", "L0_shared4", "fused_on", "fused_off"):
    info = json.loads((base / d / "info.json").read_text()) if (base / d / "info.json").exists() else {}
    syn = base / f"syn_{d}"
    row = dict(design=d, cost=round(info.get("cost", float("nan")), 1), exact=info.get("matches_numpy"),
               tables=info.get("opcodes", {}).get("8", 0), latency_cycles=info.get("latency_cycles"))
    if (syn / "wns.txt").exists():
        text = (syn / "util.rpt").read_text()

        def val(name, text=text):
            m = re.search(r"\|\s*" + re.escape(name) + r"\s*\|\s*([\d.]+)\s*\|", text)
            return int(float(m.group(1))) if m else 0

        row.update(LUT=val("CLB LUTs"), LUT_logic=val("LUT as Logic"), FF=val("CLB Registers"), CARRY8=val("CARRY8"),
                   WNS=float((syn / "wns.txt").read_text().strip()))
        row["LUT_per_cost"] = round(row["LUT"] / info["cost"], 3) if info.get("cost") else None
    rows.append(row)
    print(json.dumps(row))
(base / "summary.json").write_text(json.dumps(rows, indent=1))
