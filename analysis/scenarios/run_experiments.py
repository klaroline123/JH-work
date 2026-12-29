from pathlib import Path
import sys,hashlib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
O=Path(__file__).resolve().parent
ROOT=O
sys.path.insert(0,str(ROOT))
import run_rigidity_stress_test as rev
read=rev.read
names=rev.names
cn=['博罗','贵港','高要','石角','武宣','天生桥','六站']
scales=[.6,.8,.9,1.,1.1,1.2,1.4]
cuts=[(0.,0.),(.2,0.),(.3,0.),(.3,.05)]
periods={'1979-2018':480,'1979-2013':420}
def save(rows,name):
    frame=pd.DataFrame(rows)
    frame.to_csv(O/(name+'.csv'),index=False,encoding='utf-8-sig')
    return frame
def baseline():
    M=read(rev.INPUT/'monthly_master.csv')
    par=read(rev.INPUT/'basin_parameters.csv')
    w=read(rev.PROJECT/'JHchugao/修改/训练数据2.csv')
    prev=read(ROOT/'rigidity_baseline_check.csv').set_index('station')
    shift=read(ROOT/'rigidity_historical_shift_summary.csv').query("reference=='V2013' and rigid_cut==0 and theta==.3").set_index('station')
    checks=[]; sites={}
    for i,row in enumerate(par.itertuples()):
        name=names[i]
        g=M[M.Basin_ID==row.Basin_ID].sort_values('Date')
        sec=w[(w.City_ID==row.Basin_ID)&w.Year.between(1979,2013)].sort_values('Year')
        b,(q,h,T,C)=rev.baseline(g,row,sec,name)
        assert b['basin']==prev.at[name,'basin']
        for k in ['V2013','P1979','P2013','Q_N','C_N','B_N','invariant','sensitive']:
            np.testing.assert_allclose(b[k],prev.at[name,k],rtol=1e-12)
        V=g.Annual_Water_Use.to_numpy()
        peak=V.max()
        yrs=g.loc[g.Annual_Water_Use==peak,'Year'].unique()
        N=[rev.metrics(q,h,T,C,b['V2013'],b[p],theta,0)['N'] for p,theta in
           [('P1979',0),('P1979',.3),('P2013',.3)]]
        assert N==shift.loc[name,['N0','N1979','N2013']].tolist()
        record={k:b[k] for k in ['station','basin','Q','Delta','C','Q_N','C_N','B_N','invariant','sensitive','P1979','P2013','V2013']}
        record.update(Vmax=peak,peak_years='/'.join(map(str,yrs)),s_max=peak/b['V2013'],
                      N0=N[0],N1979=N[1],N2013=N[2],loss=N[2]-N[1])
        checks.append(record)
        sites[name]=dict(**record,q=q,h=h,T=T,V=V,g=g)
    df=pd.DataFrame(checks)
    cols=['Q_N','C_N','B_N','invariant','sensitive','N0','N1979','N2013','loss']
    assert df[cols].sum().tolist()==[241,274,668,604,333,812,702,746,44]
    assert df.loss.tolist()==[20,5,2,13,1,3]
    df=pd.concat([df,pd.DataFrame([dict(station='All',**df[cols].sum().to_dict())])],ignore_index=True)
    save(df,'baseline_vmax')
    print(df[['station','V2013','Vmax','peak_years','s_max']+cols].to_string(index=False),flush=True)
    return sites
if __name__=='__main__':
    if not __debug__: raise RuntimeError('Assertions required')
    with threadpool_limits(1):
        stations=baseline()
        if '--baseline-only' in sys.argv:sys.exit(0)
        from experiments import execute
        execute(stations)
