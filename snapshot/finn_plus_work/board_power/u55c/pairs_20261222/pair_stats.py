# pair_stats.py <run base>...  : ACTIVE means; design followed by null -> difference, and the null moved to the design's temperature
import re,sys
K=0.168
def st(b):
    ph={}
    for l in open(b+'.log'):
        m=re.match(r'PHASE,(\w+),t=([\d.]+)',l)
        if m: ph[m[1]]=float(m[2])
    rows=[]
    for l in open(b+'.csv').read().split()[1:]:
        try: rows.append([float(x) for x in l.split(',')])
        except ValueError: pass
    if 'ACT_START' not in ph: return None
    v=[r for r in rows if ph['ACT_START']<=r[0]<ph.get('ACT_END',9e18)]; n=len(v)
    return dict(p=sum(r[1] for r in v)/n,t=sum(r[2] for r in v)/n,n=n,t0=v[0][2],t1=v[-1][2],s=ph['ACT_START'],e=ph.get('ACT_END'),done='ACT_END' in ph)
B=sys.argv[1:]; R=[st(b) for b in B]; name=lambda b:re.sub(r'_2026.*','',b.split('/')[-1])
for b,r in zip(B,R): print(name(b).ljust(13),'n/a' if not r else 'ACT %.3f W (%d) FPGA %.1f C (%.0f->%.0f)%s'%(r['p'],r['n'],r['t'],r['t0'],r['t1'],'' if r['done'] else ' INCOMPLETE'))
for i in range(len(B)-1):
    a,z=R[i],R[i+1]
    if name(B[i])!='r18_null' and name(B[i+1])=='r18_null' and a and z:
        d=a['t']-z['t']
        print('%-13s design-null raw %.3f W; dT %+.1f C; null at design temperature %.3f -> %.3f W%s; gap ACT_END->null ACT_START %s s'%(name(B[i]),a['p']-z['p'],d,z['p']+K*d,a['p']-z['p']-K*d,'  [|dT|>2]' if abs(d)>2 else '','%.0f'%(z['s']-a['e']) if a['e'] else 'n/a'))
