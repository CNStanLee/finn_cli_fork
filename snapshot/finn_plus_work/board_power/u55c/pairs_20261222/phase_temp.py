import re,sys
L=open(sys.argv[1]).read().splitlines(); ph={}
for l in L:
    m=re.match(r'(PHASE,)?(\w+),t=([\d.]+)',l)
    if m: ph[m.group(2)]=float(m.group(3))
def load(f):
    out=[]
    for l in open(f).read().split()[1:]:
        try: out.append([float(x) for x in l.split(',')])
        except ValueError: pass
    return out
r=load(sys.argv[2]); h=load(sys.argv[3])
for n,a,b in (('pre-load',r[0][0],ph.get('PRE_LOAD')),('LOADED',ph.get('LOADED'),ph.get('ACT_START')),('ACTIVE',ph.get('ACT_START'),ph.get('ACT_END')),('post',ph.get('ACT_END'),ph.get('END'))):
    if a is None or b is None: print('  %-9s n/a'%n); continue
    v=[x for x in r if a<=x[0]<b]; w=[x for x in h if a-3<=x[0]<b+3]
    m=lambda q,k:sum(x[k] for x in q)/len(q) if q else float('nan')
    print('  %-9s FPGA mean %.1f first %.0f last %.0f max %.0f | HBM mean %.1f | IntVcc mean %.1f C | host ambient %.1f CPU %.1f C fans %.0f/%.0f rpm'%(n,m(v,2),v[0][2],v[-1][2],max(x[2] for x in v),m(v,4),m(v,3),m(w,1),m(w,2),m(w,3),m(w,4)))
