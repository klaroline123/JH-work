"""Exploratory additions after comparison. C allocation, thresholds and calendar months."""
import sys
from run import P,R,F,M,sha,store,json,pd,np,dates
folder=P/sys.argv[1]
a=json.loads((folder/'audit.json').read_text())
for file,h in a['inputs'].items():
    assert sha(R/file)==h
assert sha(folder/'monthly.csv')==a['outputs']['monthly.csv']
sys.path.insert(0,str(M))
import utwdbi
d=pd.read_csv(folder/'monthly.csv',float_precision='round_trip')
m=pd.read_csv(R/'01_inputs/data/monthly_master.csv',float_precision='round_trip')
t=F/'tail_9c00f8ac5a'
checks=json.loads((t/'checks.json').read_text())
assert sha(t/'status.csv')==checks['outputs']['status.csv'] and checks['parent']==sha(F/'audit.json')
broad=pd.read_csv(t/'status.csv')
assert (d.Basin==broad.Basin).all() and (d.Date==broad.Date).all()
d['Broad']=broad.BC_both
d['D_C']=m.Demand_Rate_EqualMonth
d['Month']=m.Month
for b,g in d.groupby('Basin'):
    for k,p,l in [('CX',0,0),('CI05',0,.5),('CJ05',1,.5)]:
        sub=m.loc[g.index]
        d.loc[g.index,k]=utwdbi.calculate(dates,sub.Observed_Runoff_Volume,
                                          sub.Demand_Volume_EqualMonth,l,p)
d=d[d.Evaluate].copy()
d['Neither']=(d.SSI1>-1)&(d.SSI3>-1)
d['Both']=(d.SSI1<=-1)&(d.SSI3<=-1)
d['PressureOnly']=d.Neither&(d.ClassI=='Negative')
d['LowOnly']=d.Both&(d.ClassI=='Nonnegative')
d['FixedPressureOnly']=d.PressureOnly&(d.FixedX<0)
d['BroadPressureOnly']=d.Neither&(d.Broad=='Negative')
d['BroadLowOnly']=d.Both&(d.Broad=='Nonnegative')
stats=[]
for k in [-.5,-1,-1.5]:
    hi=(d.SSI1>k)&(d.SSI3>k)
    lo=(d.SSI1<=k)&(d.SSI3<=k)
    for method in ['X','IH1','JH1','CX','CI05','CJ05','ClassI','ClassJ','Broad']:
        neg=d[method]=='Negative' if d[method].dtype.kind not in 'fi' else d[method]<0
        pos=d[method]=='Nonnegative' if d[method].dtype.kind not in 'fi' else ~neg
        stats.append(dict(Threshold=k,Method=method,Neither=hi.sum(),Both=lo.sum(),
                          PressureOnly=(neg&hi).sum(),LowOnly=(pos&lo).sum()))
output=folder/('sensitivity_'+sha(P/'sensitivity.py')[:10])
output.mkdir(exist_ok=True)
cols=['Neither','Both','PressureOnly','LowOnly','FixedPressureOnly','BroadPressureOnly','BroadLowOnly']
monthly=d.groupby('Month')[cols].sum().reset_index()
sums=d.groupby('Basin')[cols].sum().reset_index()
case=d[(d.Basin=='Panjiang')&d.Date.between('2011-08','2012-05')]
assert len(case)==10 and (case.X<0).all() and (case.CX.iloc[-1]>0)
hashes={}
for name,table in [('thresholds',pd.DataFrame(stats)),('calendar',monthly),('site',sums),
                   ('panjiang',case),('discordant',d[d.LowOnly|d.PressureOnly])]:
    file=output/(name+'.csv')
    store(file,table.to_csv(index=False,lineterminator='\n').encode('utf-8-sig'))
    hashes[file.name]=sha(file)
store(output/'audit.json',json.dumps(dict(parent=sha(folder/'audit.json'),source=sha(t/'status.csv'),
                            code=sha(P/'sensitivity.py'),outputs=hashes),indent=2).encode())
print(output.name)
print(monthly.sum())
print(case.iloc[-1][['CX','CI05','CJ05','Broad']])
