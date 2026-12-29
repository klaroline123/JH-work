"""Check the distributed data using only the Python standard library."""
from pathlib import Path
from math import isclose
import csv
if not __debug__:raise RuntimeError("Run without -O")
root=Path(__file__).resolve().parents[1]
def read(file):
    with (root/'results'/(file+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def check(x,y):assert isclose(float(x),float(y),rel_tol=1.e-10,abs_tol=1.e-9),(x,y)
g=read('exp1_vp_grid_results')
s=read('exp1_vp_shift_summary')
c=read('exp2_offstream_removal_control')
a=read('exp2_attribution')
assert list(map(len,[g,s,c,a]))==[1792,224,84,14]
for r in g+c:
    check(r['N'],int(r['dry_N'])+int(r['wet_N']))
    check(r['months'],sum(int(r[k]) for k in ['invariant','sensitive','invariant_non_drought']))
    if int(r['N']):check(float(r['I_mean'])*int(r['N']),r['S_cum'])
key=lambda r:tuple(r[k] for k in ['station','volume_case','s','theta','r'])
index={(key(r),r['share_case']):r for r in g}
assert len(index)==1792
for r in s:
    u,v=[index[key(r),k] for k in ['P1979','P2013']]
    for col,m in [('N','N'),('S_cum','S')]:
        check(float(v[col])-float(u[col]),r['delta_'+m+'_loss'])
    check(float(r['S_existing'])+float(r['S_new']),r['delta_S_loss'])
    check(int(r['dry_loss'])+int(r['wet_loss']),r['delta_N_loss'])
for r in a:
    b={x['baseline']:x for x in c if x['station']==r['station'] and x['period']==r['period']}
    for col,m in [('N','N'),('S_cum','S')]:
        v={k:float(x[col]) for k,x in b.items()}
        for k in ['C','Q']:check(v['B_hist']-v[k],r['delta_'+m+'_off_'+k])
        for yr in ['1979','2013']:
            check((v['V2013']-v['cut_P'+yr])*100/(v['V2013']-v['C']),r['offset_'+m+'_P'+yr+'_pct'])
for row in read('peak_certificate'):
    for k in ['U','J']:assert float(row[k+'_target_upper'])<float(row[k+'_others_lower'])
assert [int(r['class_changes']) for r in read('truncation') if r['station']=='All']==[39,2,14,1]
assert [int(r['months']) for r in read('thresholds') if r['station']=='All']==[476,574,668,791,897]
print('PASS. Volumes and composition, decomposition, demand controls, offsets, peak bounds, thresholds and truncation.')

