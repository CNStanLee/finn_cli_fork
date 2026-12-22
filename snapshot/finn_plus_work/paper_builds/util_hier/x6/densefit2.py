import json,re
B='/mnt/data6/finn_plus_work/'
def rpt(p):
    d={}
    for line in open(p):
        m=re.match(r"\|(\s*)(\S+)\s*\|\s*(\S+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|",line)
        if m and len(m.group(1))//2==2: d[m.group(2)]=dict(lut=int(m.group(4)),logic=int(m.group(5)),ram=int(m.group(6)),srl=int(m.group(7)),ff=int(m.group(8)),b=2*int(m.group(9))+int(m.group(10)))
    return d
H=rpt('r18_hls_6k.rpt')
E=json.load(open(B+'ablation/x34/est_dense_r18@6000/output/report/estimate_layer_resources.json'))
G={}
for k,v in E.items():
    if k=='total': continue
    c=re.sub(r'_\d+$','',k); g=G.setdefault(c,[0,0,0,0]); g[0]+=v['LUT']; g[2]+=v['BRAM_18K']
for k,v in H.items():
    c=re.sub(r'_\d+(_0)?$','',k); g=G.setdefault(c,[0,0,0,0]); g[1]+=v['lut']; g[3]+=v['b']
for k,v in sorted(G.items(),key=lambda x:-x[1][1]): print('%-36s estLUT %8d placed %8d   estB %6d placedB %6d'%(k,*v))
F=json.load(open(B+'paper_builds/r18_hls_6k/output/report/auto_folding_config.json'))
for k in E:
    if k.startswith('MVAU'):
        h=H[k]; print('%-12s PE %s SIMD %5s est %6d placed %6d ratio %.2f logic %6d srl %5d ff %6d'%(k,F[k].get('PE'),F[k].get('SIMD'),E[k]['LUT'],h['lut'],E[k]['LUT']/h['lut'],h['logic'],h['srl'],h['ff']))
