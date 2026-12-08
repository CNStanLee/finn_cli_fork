"""usage: summary.py NAME...  : accuracy, cost and implementation results of the evaluated variants"""
import glob, json, re, sys
from pathlib import Path
J = Path("/mnt/data6/finn_plus_work/jsc")
for name in sys.argv[1:]:
    t = json.load(open(J / f"nets/{name}.json"))
    print(f"{name}: accuracy {t['acc_int'] * 100:.2f}%  W{t['wb']}{'pot' if t.get('pot') else ''} A{t['ab']} in{t['ib']}.{t['fi']}  nonzeros {sum(t['nonzeros'])} {t['nonzeros']}")
    for d in sorted(glob.glob(str(J / f"hw/{name}_*/info.json"))):
        i = json.load(open(d)); v = Path(d).parent.name[len(name) + 1:]
        s = J / f"syn/{name}_{v}"
        if not (s / "wns.txt").exists():
            print(f"   {v:8s} no implementation result"); continue
        text = (s / "util.rpt").read_text()
        row = lambda k: float(re.search(r"\|\s*" + re.escape(k) + r"\s*\|\s*([\d.]+)\s*\|", text).group(1))
        wns = float((s / "wns.txt").read_text()); fmax = 1000 / (5.0 - wns)
        lat = i.get("sim_latency", -1)
        print(f"   {v:8s} LUT {int(row('CLB LUTs')):5d}  FF {int(row('CLB Registers')):5d}  DSP {int(row('DSPs'))}  fmax {fmax:4.0f} MHz  "
              f"latency {lat} cycles = {lat * 1000 / fmax:5.1f} ns at fmax ({lat * 5.0:.0f} ns at 200 MHz{'' if wns >= 0 else ', NOT met'})  "
              f"sim errors {i.get('sim_errors', '?')}/{i.get('sim_checked', '?')}" + (f"  DA cost {i['cost']:.0f}" if 'cost' in i else ""))
