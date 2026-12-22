import json,glob,re,os,sys
B='/mnt/data6/finn_plus_work/paper_builds/r18_hls_6k/'
R=B+'FINN_TMP/vivado_stitch_proj__zt17ezd/finn_vivado_stitch_proj.runs/'
E=json.load(open('/mnt/data6/finn_plus_work/ablation/x34/est_dense_r18@6000/output/report/estimate_layer_resources.json'))
F=json.load(open(B+'output/report/auto_folding_config.json'))
def rd(f):
    t=open(f).read(); d={}
    for k,p in (('lut',r'\| (?:CLB|Slice) LUTs\*?\s*\|\s*(\d+)'),('lutmem',r'LUT as Memory\s*\|\s*(\d+)'),('ff',r'CLB Registers\s*\|\s*(\d+)'),('b36',r'RAMB36/FIFO\*?\s*\|\s*(\d+)'),('b18',r'RAMB18\s*\|\s*(\d+)'),('uram',r'URAM\s*\|\s*(\d+)')):
        m=re.search(p,t); d[k]=int(m.group(1)) if m else 0
    return d
S={}
for f in glob.glob(R+'finn_design_*_synth_1/*_utilization_synth.rpt'):
    n=os.path.basename(f)[len('finn_design_'):-len('_utilization_synth.rpt')]
    S[n]=rd(f)
json.dump(S,open('dense6k_synth.json','w'))
tot={}
def cls(n): return re.sub(r'_\d+.*$','',n)+('/wstrm' if 'wstrm' in n else '')
for n,d in S.items():
    c=tot.setdefault(cls(n),[0,0,0,0,0,0]); 
    for i,x in enumerate((1,d['lut'],d['lutmem'],d['ff'],2*d['b36']+d['b18'],d['uram'])): c[i]+=x
for k,v in sorted(tot.items(),key=lambda x:-x[1][1]): print(f'{k:40s}',v)
print('sum',[sum(v[i] for v in tot.values()) for i in range(6)])
print('%-14s %4s %4s %8s %8s %8s %6s %6s %6s'%('layer','PE','SIMD','est','unit','wstrm','ratio','bEst','bMeas'))
se=sm=0
for k in E:
    if not k.startswith('MVAU'): continue
    u=S.get(k+'_0',{}); w=S.get(k+'_wstrm_0',{}) or S.get(k+'_wstrm_0_0',{})
    m=u.get('lut',0)+w.get('lut',0); b=sum(2*x.get('b36',0)+x.get('b18',0) for x in (u,w)); se+=E[k]['LUT']; sm+=m
    print('%-14s %4s %4s %8d %8d %8d %6.2f %6d %6d %d'%(k,F[k].get('PE'),F[k].get('SIMD'),E[k]['LUT'],u.get('lut',0),w.get('lut',0),E[k]['LUT']/max(m,1),E[k]['BRAM_18K'],b,u.get('uram',0)+w.get('uram',0)))
print(se,sm,se/sm)
