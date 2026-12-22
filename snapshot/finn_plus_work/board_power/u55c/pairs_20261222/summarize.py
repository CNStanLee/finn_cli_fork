import re, sys
log, csv, rc = sys.argv[1], sys.argv[2], sys.argv[3]
L = open(log).read().splitlines()
ph = {}
for l in L:
    m = re.match(r'(PHASE,)?(\w+),t=([\d.]+)', l)
    if m:
        ph[m.group(2)] = float(m.group(3))
rows = []
for l in open(csv).read().splitlines()[1:]:
    p = l.split(',')
    try:
        rows.append((float(p[0]), float(p[1]), float(p[2] or 'nan'), float(p[3] or 'nan')))
    except ValueError:
        pass
t_first, t_last = rows[0][0], rows[-1][0]
def avg(a, b, k=1):
    v = [r[k] for r in rows if a <= r[0] < b]
    return (sum(v) / len(v), len(v)) if v else (float('nan'), 0)
segs = [('pre-load (before xclbin load)', t_first, ph.get('PRE_LOAD', t_first)),
        ('LOADED idle', ph.get('LOADED'), ph.get('ACT_START')),
        ('ACTIVE', ph.get('ACT_START'), ph.get('ACT_END')),
        ('post idle', ph.get('ACT_END'), ph.get('END')),
        ('after DONE', ph.get('END'), t_last + 1)]
print('log:', log)
print('run.sh exit code:', rc)
for l in L:
    if re.match(r'(stimulus|reference|xclbin loaded|buffers|pass \d|passes:|null|   frame|FRAMES|MISMATCHES|RESULT|DONE)', l):
        print(l)
if 'ACT_START' in ph and 'ACT_END' in ph:
    print('active phase length: %.2f s' % (ph['ACT_END'] - ph['ACT_START']))
print('card power (xbutil electrical, ~%.2f s per sample):' % ((t_last - t_first) / max(1, len(rows) - 1)))
for n, a, b in segs:
    if a is None or b is None:
        print('  %-30s n/a' % n); continue
    p, c = avg(a, b)
    print('  %-30s %7.3f W  (%d samples, %.1f s)' % (n, p, c, b - a))
    if n == 'ACTIVE':
        v = [r[1] for r in rows if a <= r[0] < b][1:]
        if v:
            print('  %-30s %7.3f W  (%d samples)' % ('ACTIVE without 1st sample', sum(v) / len(v), len(v)))
print('temperatures: FPGA max %.0f C, Int Vcc max %.0f C' % (max(r[2] for r in rows), max(r[3] for r in rows)))
