"""Post-review checks. Pure read of the frozen observations, allocation and fitted results."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.stats import chi2,t
P=Path(__file__).resolve().parent
R=P.parents[1];A=R/'05_results/0cd7fb9a9b10'
D=P/'release/evidence';D.mkdir(parents=True,exist_ok=True)
files={}
def read(p):
    files[p]=hashlib.sha256(p.read_bytes()).hexdigest()
    if p.parent==A:assert files[p]==json.loads((A/'audit.json').read_text())['outputs'][p.name]
    return pd.read_csv(p,float_precision='round_trip')
def write(d,n):
    d.to_csv(D/(n+'.csv'),index=False,encoding='utf-8-sig',lineterminator='\n')
def pairs(a):
    d=np.diff(np.r_[0,a.astype('int64'),0])
    st=np.where(d==1)[0];ed=np.where(d==-1)[0]
    return st,ed
def metrics(a):
    st,ed=pairs(a)
    return [int(a.sum()),len(st),int((ed-st).max(initial=0))]
def flips(a,b):
    s,e=pairs(a);s2,e2=pairs(b)
    return [np.count_nonzero(a!=b),len(set(s)^set(s2)),len(set(e[e<len(a)])^set(e2[e2<len(b)]))]
sites=['Dongjiang','Yujiang','Xijiang','Beijiang','Hongliu','Panjiang']
master=read(R/'01_inputs/data/monthly_master.csv')
m=read(R/'02_models/final_v1/8241e124c7ba/monthly.csv')
sc=read(A/'scenario.csv').query("Model=='P0_50'").set_index('Basin')
reg=read(A/'regression.csv').query("Model=='P0_50' and Spec=='Level' and Response=='ExtraMonths'").set_index('Basin')
sector=read(A/'sector_year.csv').query("Model=='P0_50'")
rows=[];changes=[];diagnostics=[];checkfig=[]
for site in sites:
    g=master[master.Basin_ID==site].sort_values('Date')
    f=m[m.Basin==site].sort_values('Date')
    assert len(g)==len(f)==480 and list(g.Date.str[:7])==list(f.Date)
    Q=g.Instream_Flow_Requirement.to_numpy()
    actual=g.Demand_Rate_Conserving.to_numpy()
    s=g.Observed_Runoff_Rate.to_numpy()
    assert min(s)>0 and np.allclose(actual,Q+g.Allocation_Adjustment+g.Annual_Water_Use/(g.Days_In_Year*86400))
    def index(rate):
        assert rate.min()>0
        num=den=0.;out=[]
        for x in np.log(s/rate):
            num=x+.5*num;den=1+.5*den
            out.append(num/den)
        return np.array(out)
    assert np.allclose(index(actual),f.B0_H1,rtol=0,atol=2e-13)
    # Scenario-only derivative: the tolerance is an additive offset to the required
    # rate, scaled by the documented Q. No change to allocation or annual volumes.
    for typ,base in [('Q',Q),('B',actual)]:
        ref=index(base)<0
        assert ref.sum()==sc.loc[site,'Q' if typ=='Q' else 'Full']
        prior=np.zeros(480,dtype=bool)
        for pct in [-20,-10,0,10,20]:
            label=index(base+Q*pct/100)<0
            assert (label>=prior).all()
            prior=label
            rows.append([site,typ,pct,*metrics(label),*flips(label,ref)])
            for k in np.where(label!=ref)[0]:
                changes.append([site,typ,pct,g.Date.iloc[k][:7],int(ref[k]),int(label[k])])
    r=sector[sector.Basin==site].sort_values('Year')
    Y=r.ExtraMonths.to_numpy().astype(float);n=len(Y)
    assert n==35 and np.array_equal(Y,((index(actual)<0).astype(int)-(index(Q)<0))[:420].reshape(35,12).sum(1))
    vol=r.Use_billion_m3.to_numpy();Z=np.column_stack([np.ones(n),(vol-vol.mean())/vol.std(),np.arange(n)-n/2,10*r.NonIrrigationShare])
    inv=np.linalg.inv(Z.T@Z)
    beta=np.linalg.lstsq(Z,Y,rcond=None)[0]
    resid=Y-Z@beta
    df=n-Z.shape[1]
    z=Z*resid[:,None];V=z.T@z
    for k in [1,2]:
        v=z[k:].T@z[:-k]
        V+=(1-k/3)*(v+v.T)
    se=np.sqrt((inv@V@inv)[-1,-1]*n/df)
    lo,hi=beta[-1]+np.array([-1,1])*t.ppf(.975,df)*se
    pval=2*t.sf(abs(beta[-1]/se),df)
    rr=reg.loc[site]
    assert np.allclose([beta[-1],lo,hi,pval],rr[['Beta10','Low95','High95','HACp']].to_numpy(float),atol=2e-10,rtol=0)
    dw=np.diff(resid)@np.diff(resid)/(resid@resid)
    # Descriptive diagnostics only. Auxiliary LM p-values rely on large-sample assumptions.
    bp=n*(1-np.sum((resid**2-Z@np.linalg.lstsq(Z,resid**2,rcond=None)[0])**2)/np.sum((resid**2-np.mean(resid**2))**2))
    h=np.diag(Z@inv@Z.T)
    cook=resid**2/(4*(resid@resid/df))*h/(1-h)**2
    jack=[np.linalg.lstsq(np.delete(Z,j,axis=0),np.delete(Y,j),rcond=None)[0][-1] for j in range(n)]
    diagnostics.append([site,n,beta[-1],lo,hi,pval,rr.Holm6,rr.VIF,dw,np.corrcoef(resid[:-1],resid[1:])[0,1],bp,chi2.sf(bp,3),cook.max(),r.Year.iloc[cook.argmax()],min(jack),max(jack)])
df=pd.DataFrame(rows,columns='Basin Scenario OffsetPctQ Negative Runs Longest Flips OnsetSymmetricDiff ExitSymmetricDiff'.split())
write(df,'threshold_diagnostics')
write(pd.DataFrame(changes,columns='Basin Scenario OffsetPctQ Date ReferenceStress ScenarioStress'.split()),'threshold_changes')
print(df.query("Scenario=='B'").pivot(index='Basin',columns='OffsetPctQ',values='Negative'))
print(df.groupby(['Scenario','OffsetPctQ'])[['Negative','Runs','Flips']].sum())
diag=pd.DataFrame(diagnostics,columns='Basin N Beta10 L95 U95 HACp Holm6 VIF DW Rho1 KoenkerLM LMp MaxCook YearCook MinDelete1 MaxDelete1'.split())
write(diag,'rigidity_diagnostics');print(diag.round(3).to_string(index=False))
write(read(A/'trend.csv').query("Model=='P0_50'"),'trend_blocks')
write(read(A/'regression.csv').query("Model=='P0_50'"),'regression_full')
tr=read(R/'03_tests/truncation.csv').query("kernel=='R2' and p==1")
write(tr,'legacy_truncation')
orig=read(R/'01_inputs/results/original_reproduction.csv')
print('legacy',[(col,(orig[col]<0).sum()) for col in ['Original','Archived','Table2']])
assert len(read(R/'04_validation/table3_review.csv'))==27
six=read(P.parent/'05_six_sites/release/data/Fig06_monthly.csv')
assert len(six)==162 and six.Imin.min()>-3 and six.Imax.max()<2.6 and six.J.between(-3,2.6).all()
print(six.groupby('Basin').Observed_Runoff_Rate.max())
for p,hsh in files.items():assert hashlib.sha256(p.read_bytes()).hexdigest()==hsh
(D/'sources.json').write_text(json.dumps({p.relative_to(R).as_posix():v for p,v in files.items()},indent=2,ensure_ascii=False),encoding='utf8')
