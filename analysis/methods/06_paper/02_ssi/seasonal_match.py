"""Post hoc diagnostic. Hold the site AND ending calendar month counts fixed."""
from run import P,sys,pd,np,sha,json,match,store
F=P/sys.argv[1]
a=json.loads((F/'audit.json').read_text())
assert sha(F/'monthly.csv')==a['outputs']['monthly.csv']
df=pd.read_csv(F/'monthly.csv',float_precision='round_trip').query('Evaluate').copy()
df['Month']=df.Date.str[-2:]
rows=[]
for key in ['FixedX','X','IH1','JH1']:
    for ssi in ['SSI1','SSI3']:
        for (b,m),g in df.groupby(['Basin','Month']):
            f=g[key].to_numpy()<0
            z=g[ssi].to_numpy()
            _,_,_,lo,hi,expected=match(z,f)
            # Sort both ways for boundary ties.
            assert f[np.lexsort((f,z))[:f.sum()]].sum()==lo
            assert f[np.lexsort((~f,z))[:f.sum()]].sum()==hi
            rows.append(dict(Basin=b,Month=m,Model=key,SSI=ssi,N=len(g),K=f.sum(),
                             Lower=lo,Upper=hi,Expected=expected))
result=pd.DataFrame(rows)
total=result.groupby(['Model','SSI'])[['K','Lower','Upper','Expected']].sum()
assert total.loc[('FixedX','SSI1'),'Lower']==total.loc[('FixedX','SSI1'),'K']
total['Fraction']=total.Expected/total.K
print(total.to_string())
folder=F/('seasonal_'+sha(P/'seasonal_match.py')[:10])
folder.mkdir(exist_ok=True)
print(folder.name)
for name,x in [('strata',result),('pooled',total.reset_index())]:
    store(folder/(name+'.csv'),x.to_csv(index=False,lineterminator='\n').encode('utf-8-sig'))
