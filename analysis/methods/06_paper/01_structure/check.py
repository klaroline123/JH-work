"""Regenerate the structure-stage evidence without editing any existing file."""
from pathlib import Path
from collections import Counter, defaultdict
from math import log, fsum, isclose
import csv
import hashlib
import io
import json
import sys

if not __debug__:
    raise RuntimeError("Run without -O to enable checks")
HERE = Path(__file__).resolve().parent
R = HERE.parents[1]
F = R/'02_models/final_v1/8241e124c7ba'
T = F/'tail_9c00f8ac5a'
A = R/'05_results/0cd7fb9a9b10'
V = A/'checks_95d794e9dd'
G = R/'05_memory/synthesis_v6/b0ec4e6e8bc8'
M = R/'01_inputs/data/monthly_master.csv'
ids = ['Dongjiang','Yujiang','Xijiang','Beijiang','Hongliu','Panjiang']


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def emit(name, rows):
    buf = io.StringIO(newline='')
    w = csv.DictWriter(buf, fieldnames=rows[0], lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    path = HERE/name
    if path.exists():
        assert path.read_text(encoding='utf-8-sig') == buf.getvalue(), name
    else:
        with path.open('x', encoding='utf-8-sig', newline='') as f:
            f.write(buf.getvalue())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(folder, filename='audit.json'):
    return json.loads((folder/filename).read_text(encoding='utf-8'))


def checked(folder, filename, record):
    assert sha(folder/filename) == record['outputs'][filename], filename
    return read(folder/filename)


base = audit(F)
assert base['result'] == 'PASS'
for path, digest in base['inputs'].items():
    assert sha(R/path) == digest, path
for path, digest in audit(A)['inputs'].items():
    assert sha(R.parents[1]/path) == digest, path
ta, va = audit(T,'checks.json'), audit(V,'verification.json')
assert ta['status'] == va['status'] == 'PASS'
assert ta['parent'] == sha(F/'audit.json') and va['audit'] == sha(A/'audit.json')
monthly = checked(F,'monthly.csv',base)
tail = checked(T,'status.csv',ta)
roots = checked(G,'roots.csv',audit(G))
master = read(M)
assert len(monthly) == len(tail) == len(master) == 2880
assert len(read(R/'04_validation/table3_review.csv')) == 27
by_month = defaultdict(list)
for r in roots:
    if 0 < float(r['Root']) < .5:
        assert r['LeftSign'] != r['RightSign']
        by_month[r['Basin_ID'],r['Date'],r['p']].append(float(r['Root']))

# Verify signs by summing each lag polynomial inside every interval, using
# independently reconstructed monthly logs and volumes from the input master.
def score(history, p, lam):
    weights = [lam**k for k in range(len(history))]
    def total(col):
        return fsum(w*x[col] for w,x in zip(weights,reversed(history)))
    return total(2)/fsum(weights) if p=='0' else log(total(0)/total(1))


group = defaultdict(Counter)
cross = []
hidden = []
for i,(m,t,u) in enumerate(zip(monthly,tail,master)):
    b = ids[i//480]
    j = i%480
    date = f'{1979+j//12}-{1+j%12:02d}'
    assert b == t['Basin'] == m['Basin'] == u['Basin_ID']
    assert date == t['Date'] == m['Date'] == u['Date'][:7]
    if j == 0:
        history = []
        prev = None
    s,d = float(u['Observed_Runoff_Volume']),float(u['Demand_Volume_Conserving'])
    assert s == float(m['Supply_m3']) and d == float(m['Demand_B_m3']) and min(s,d)>0
    history.append((s,d,log(s/d)))
    now = s<d
    kind = 'Initial' if prev is None else {
        (False,True):'Entry',(True,False):'Return',
        (True,True):'Still deficit',(False,False):'Still nonnegative'}[prev,now]
    entry = dict(Basin=b,Date=date,State=kind,InstantNegative=int(now))
    for p in ['0','1']:
        key = 'B'+p
        rr = sorted(by_month[b,date,p])
        assert len(rr) <= 2
        edges = [0.,*rr,.5]
        signs = [score(history,p,(x+y)/2)<0 for x,y in zip(edges,edges[1:])]
        assert signs[0]==now and all(x!=y for x,y in zip(signs,signs[1:]))
        half = score(history,p,.5)
        assert isclose(half,float(m[key+'_H1']),abs_tol=1e-12) and signs[-1]==(half<0)
        label = 'Variable' if rr else ('Negative' if now else 'Nonnegative')
        assert m[key+'_geometric']==label
        entry[key] = label
        if rr and now==(half<0):
            mid = sum(rr)/2
            hidden.append(dict(Basin=b,Date=date,p=p,FirstRoot=rr[0],SecondRoot=rr[1],
                               Instant=log(s/d),Quarter=score(history,p,.25),
                               InteriorLambda=mid,InteriorScore=score(history,p,mid),Half=half))
        for family,status in [('Geometric',label),('StepCap',t[key]),('CurrentHalf',m[key+'_status'])]:
            for station in [b,'All']:
                for k in [kind,'All']+([] if j==0 else ['Crossing' if now!=prev else 'Same side']):
                    group[family,p,station,k][status] += 1
    prev = now
    cross.append(entry)

rows = []
for (family,p,b,k),c in group.items():
    n = sum(c.values())
    assert n == c['Variable']+c['Negative']+c['Nonnegative']
    rows.append(dict(Family=family,p=p,Basin=b,State=k,N=n,AlwaysNegative=c['Negative'],
                     AlwaysNonnegative=c['Nonnegative'],Sensitive=c['Variable'],
                     Percent=round(100*c['Variable']/n,3)))


def counts(k, b='All', p='0'):
    c = group['Geometric',p,b,k]
    return c['Variable'],sum(c.values())


assert [counts(k) for k in ['All','Initial','Entry','Return','Still deficit','Still nonnegative']] == [
    (333,2880),(0,6),(200,244),(65,246),(64,619),(4,1765)]
assert counts('All',p='1')==(410,2880)
paired = Counter((r['State'],r['B0']=='Variable',r['B1']=='Variable')
                 for r in cross if r['State'] in ('Entry','Return'))
assert paired == {('Entry',True,True):200, ('Entry',False,True):19,
                  ('Entry',False,False):25, ('Return',True,True):46,
                  ('Return',True,False):19, ('Return',False,False):181}
assert counts('Still deficit',p='1') == (145,619)
assert counts('Still nonnegative',p='1') == (0,1765)
assert [group[f,'0','All',k]['Variable'] for f in ['StepCap','CurrentHalf']
        for k in ['All','Crossing','Same side']] == [363,293,70,846,359,487]
assert Counter((float(m['Instant'])<0,float(m['B0_H1'])<0) for m in monthly)=={
    (True,False):264,(False,True):64,(True,True):604,(False,False):1948}
for b in ids:
    x,n = counts('Crossing',b)
    y,m = counts('Same side',b)
    assert x*m>y*n
assert Counter(r['p'] for r in hidden)=={'0':5,'1':2}
assert any(r['Basin']=='Xijiang' and r['Date']=='2014-03' and r['Quarter']>0
           and r['InteriorScore']<0 for r in hidden)
# Common lambda across all stations. Pointwise extrema cannot replace these ranks.
cells = checked(A,'common_cells.csv',audit(A))
summary = []
for p in ['0','1']:
    sub = [r for r in cells if r['p']==p and float(r['Right'])<=.5]
    probes = defaultdict(list)
    for r in sub:
        probes[r['Probe']].append(r)
    for batch in probes.values():
        assert sorted(r['Basin'] for r in batch)==sorted(ids)
        for key in ('Months','MeanDuration'):
            best = max(float(r[key]) for r in batch)
            assert [r['Basin'] for r in batch if float(r[key])==best]==['Dongjiang']
    for b in ids:
        data = [r for r in sub if r['Basin']==b]
        out = dict(p=p,Basin=b)
        for k in ('Months','Runs','MeanDuration','RunsRank','Extra','HY2004','Sen10'):
            values = [float(r[k]) for r in data]
            out[k+'Min'],out[k+'Max'] = min(values),max(values)
        summary.append(out)
assert (summary[0]['MonthsMin'],summary[0]['MonthsMax'])==(192,219)
assert (summary[0]['ExtraMin'],summary[0]['ExtraMax'])==(171,180)
peak = checked(V,'peak_bound.csv',va)
spells = checked(V,'spells.csv',va)
for p in ['0','1']:
    bounds = sorted((float(r['Left']),float(r['Right'])) for r in peak if r['p']==p)
    assert bounds[0][0]==0 and bounds[-1][1]==.5 and all(a[1]==b[0] for a,b in zip(bounds,bounds[1:]))
    assert all(float(r['TargetUpper'])<float(r['OthersLower']) for r in peak if r['p']==p)
    assert {(r['First'],r['Last']) for r in spells if r['p']==p and r['Basin']=='Panjiang'}=={('2011-08','2012-05')}
    assert {int(r['Duration']) for r in spells if r['p']==p and r['Basin']=='Dongjiang'}=={18,19}
tr = [r for r in checked(A,'trend.csv',audit(A)) if r['Block']=='3']
assert len(tr)==168 and all(min(float(r['MKholm']),float(r['Pholm']))>.05 for r in tr)
emit('transition_months.csv',cross)
emit('transition_summary.csv',rows)
emit('endpoint_exceptions.csv',hidden)
emit('spatial_summary.csv',summary)
print('PASS',sys.version.split()[0],len(cross),'months,',len(hidden),'endpoint exceptions across two formulations')
