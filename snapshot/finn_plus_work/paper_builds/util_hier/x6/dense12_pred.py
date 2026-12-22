# 2026-12-17: LUT of the dense 8k and 12k FPS designs, each matrix layer scaled by placed/estimated of the same layer at 6k FPS
import json,re,sys
sys.argv=['x']; exec(open('densefit2.py').read().split("G={}")[0])
B='/mnt/data6/finn_plus_work/'
for t in (6000,8000,12000):
    d=B+f'ablation/x34/est_dense_r18@{t}/output/report/'
    e=json.load(open(d+'estimate_layer_resources.json')); f=json.load(open(d+'auto_folding_config.json'))
    mv=[k for k in e if k.startswith('MVAU')]
    raw=sum(e[k]['LUT'] for k in mv); cal=sum(e[k]['LUT']*H[k]['lut']/E[k]['LUT'] for k in mv if k in H and k in E)
    print(t,'total est',e['total']['LUT'],'MVAU est',raw,'scaled',round(cal),'lanes',sum((f[k].get('PE') or 1)*(f[k].get('SIMD') or 1) for k in mv), 'missing',[k for k in mv if k not in H])
    if t!=6000: print({k:(f[k].get('PE'),f[k].get('SIMD')) for k in mv})
print('rest placed 6k', sum(v['lut'] for k,v in H.items() if not k.startswith('MVAU')))
