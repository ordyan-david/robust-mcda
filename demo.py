"""Synthetic example for an academic discussion draft; not enterprise observations.
Run with Python 3; SciPy is used only for independent verification.
All scales, uncertainty bounds, preference weights and tau are illustrative.
"""
import json
from pathlib import Path
from scipy.optimize import linprog

NAMES = ['A1', 'A2', 'A3', 'A4', 'A5', 'A6']
CRITERIA = [
    {'id':'C1','name':'Затраты на программу','unit':'млн руб.','direction':'min','anchors':[4,10]},
    {'id':'C2','name':'Сокращение годового времени простоев','unit':'%','direction':'max','anchors':[0,40]},
    {'id':'C3','name':'Сокращение удельного энергопотребления','unit':'%','direction':'max','anchors':[0,20]},
    {'id':'C4','name':'Срок внедрения','unit':'нед.','direction':'min','anchors':[4,16]},
]
MID = [[5.0,18,7,6],[6.2,33,14,8],[6.0,29,13,8],[5.6,27,10,9],[8.2,38,19,10],[7.0,35,16,11]]
RAD = [[.2,1,.5,.5],[.8,6,4,1.5],[.2,1.5,1,.5],[.4,2,1,.5],[.8,2,1,1],[.4,3,2,2]]
W0 = [.30,.35,.20,.15]
WLO = [.25,.30,.15,.10]
WHI = [.35,.40,.25,.20]
TAU = .08


def max_lin(d, lo, hi):
    """Exact greedy optimizer over a bounded simplex; independent LP verification."""
    w = list(lo)
    remainder = 1 - sum(w)
    assert sum(lo) <= 1 <= sum(hi)
    for j in sorted(range(len(d)), key=lambda j:d[j], reverse=True):
        x = min(remainder,hi[j]-w[j]); w[j] += x; remainder -= x
    assert abs(sum(w)-1)<1e-10
    value=sum(a*b for a,b in zip(w,d))
    lp=linprog([-v for v in d],A_eq=[[1]*len(d)],b_eq=[1],bounds=list(zip(lo,hi)),method='highs')
    assert lp.success,lp.message
    assert abs(value+lp.fun)<1e-10,(value,lp.fun)
    return value,w,abs(value+lp.fun)


def norm(row):
    out=[]
    for x,c in zip(row,CRITERIA):
        l,h=c['anchors']
        assert l-1e-12 <= x <= h+1e-12,(x,c)
        out.append((x-l)/(h-l) if c['direction']=='max' else (h-x)/(h-l))
    return out

RAW_LO=[[x-r for x,r in zip(row,rad)] for row,rad in zip(MID,RAD)]
RAW_HI=[[x+r for x,r in zip(row,rad)] for row,rad in zip(MID,RAD)]
FEASIBLE=[i for i in range(len(NAMES)) if RAW_HI[i][0]<=8.5 and RAW_HI[i][3]<=12]
assert FEASIBLE==[0,1,2,3]


def calc(scale=1,fixed_weights=False):
    """Keep the initially robust feasible set fixed for attribution comparisons.
    Only bounds of these feasible programs are hypothetically refined. Bounds
    of A5 and A6 remain unchanged, so they stay excluded under all scenarios.
    """
    raw_lo=[[x-(scale if i in FEASIBLE else 1)*r for x,r in zip(row,rad)] for i,(row,rad) in enumerate(zip(MID,RAD))]
    raw_hi=[[x+(scale if i in FEASIBLE else 1)*r for x,r in zip(row,rad)] for i,(row,rad) in enumerate(zip(MID,RAD))]
    assert [i for i in range(len(NAMES)) if raw_hi[i][0]<=8.5 and raw_hi[i][3]<=12]==FEASIBLE
    nzmid=[norm(row) for row in MID]
    nzlo=[[min(a,b) for a,b in zip(norm(l),norm(h))] for l,h in zip(raw_lo,raw_hi)]
    nzhi=[[max(a,b) for a,b in zip(norm(l),norm(h))] for l,h in zip(raw_lo,raw_hi)]
    out=[]; comparisons=[]
    for i in FEASIBLE:
        best=(0,None,None)
        for k in FEASIBLE:
            if i==k:continue # self-regret is exactly zero, not upper minus lower
            d=[a-b for a,b in zip(nzhi[k],nzlo[i])]
            val,w,err=max_lin(d,W0 if fixed_weights else WLO,W0 if fixed_weights else WHI)
            comparisons.append({'candidate':NAMES[i],'challenger':NAMES[k],'max_difference':val,'weights':w,'lp_error':err})
            if val>best[0]:best=(val,k,w)
        out.append({'id':NAMES[i],'nominal':sum(a*b for a,b in zip(W0,nzmid[i])),
                    'normalized_nominal':nzmid[i],'normalized_lower':nzlo[i], 'normalized_upper':nzhi[i],
                    'regret':best[0],'worst_challenger':NAMES[best[1]] if best[1] is not None else None,
                    'worst_weights':best[2]})
    winner=min(out,key=lambda a:a['regret'])
    return {'alternatives':out,'comparisons':comparisons,'minimax':winner['id'],
            'minimum_regret':winner['regret'],'decision':'recommend_with_tolerance' if winner['regret']<=TAU else 'refine_inputs',
            'max_lp_error':max(c['lp_error'] for c in comparisons)}


def main():
    allcases={'nominal':calc(0,True),'weights_only':calc(0),'data_only':calc(1,True),'both':calc(1),
              'refined_half':calc(.5)}
    sensitivity=[{'lambda':x,**calc(x)} for x in [0,.25,.5,.75,1]]
    for i in range(4):
        seq=[x['alternatives'][i]['regret'] for x in sensitivity]
        assert all(a<=b+1e-12 for a,b in zip(seq,seq[1:]))
    r={'status':'all numbers are synthetic; no empirical effect or statistical coverage asserted',
       'criteria':CRITERIA,'constraints':{'maximum_cost_million_rub':8.5,'maximum_implementation_weeks':12},
       'weights':{'nominal':W0,'lower':WLO,'upper':WHI,'sum':1},'tolerance':TAU,
       'data':[{'id':n,'nominal':m,'half_width':r,'lower':lo,'upper':hi,'robust_feasible':i in FEASIBLE}
               for i,(n,m,r,lo,hi) in enumerate(zip(NAMES,MID,RAD,RAW_LO,RAW_HI))],
       'cases':allcases,'sensitivity':sensitivity,
       'verification':'Every pairwise maximum independently checked with scipy.optimize.linprog(method=highs); tolerance 1e-10; sensitivity monotonicity verified on the fixed robust feasible set.'}
    target=Path(__file__).with_name('results.json')
    target.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
    for name,c in allcases.items():
        print(name, [(a['id'],round(a['nominal'],6),round(a['regret'],6)) for a in c['alternatives']],c['decision'])
    print('sensitivity',[(c['lambda'],c['minimum_regret'],c['decision']) for c in sensitivity])
    print('maximum LP discrepancy',max(c['max_lp_error'] for c in allcases.values()))
    print('saved',target)

if __name__=='__main__':main()
