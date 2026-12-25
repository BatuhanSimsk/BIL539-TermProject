#!/usr/bin/env python3
"""CPU-only verification of selected M5 results, using the original research ZIPs.
No training, inference, raw images, network, or third-party Python packages.
Usage: python reproduce_m5.py --archives PATH [PATH ...] --out audit_results.json
"""
import argparse, csv, gzip, hashlib, io, json, math, zipfile
from pathlib import Path

def locate(root_dirs, name):
    matches = sorted({p.resolve() for r in root_dirs for p in ([r] if r.is_file() and r.name == name else r.rglob(name) if r.is_dir() else [])})
    if not matches:
        raise FileNotFoundError(f"Missing {name}; provide the original archive in --archives.")
    hashes={hashlib.sha256(p.read_bytes()).hexdigest() for p in matches}
    if len(hashes)>1:
        raise ValueError(f"Conflicting copies of {name}: {matches}. Choose one directory explicitly.")
    return matches[0]

def read_rows(path, filename):
    with zipfile.ZipFile(path) as z:
        names=[n for n in z.namelist() if n==filename or n.endswith('/'+filename)]
        if len(names)!=1:
            raise ValueError(f"Expected one {filename} in {path.name}, found {names}")
        b=z.read(names[0])
    if filename.endswith('.gz'):
        b=gzip.decompress(b)
    return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))

def metrics(y,p):
    assert len(y)==len(p)>0 and set(y)==set(range(4)) and set(p)<=set(range(4))
    c=[[0]*4 for _ in range(4)]
    for a,b in zip(y,p): c[a][b]+=1
    n=len(y); supports=[sum(row) for row in c]
    f1=[2*c[i][i]/(supports[i]+sum(c[j][i] for j in range(4))) for i in range(4)]
    rec=[c[i][i]/supports[i] for i in range(4)]
    pre=[sum(c[i][j] for j in range(4) if j//2==i//2)/supports[i] for i in range(4)]
    exact=sum(c[i][i] for i in range(4))
    within=sum(c[i][j] for i in range(4) for j in range(4) if i!=j and i//2==j//2)
    fn=sum(c[i][j] for i in [2,3] for j in [0,1])
    fp=sum(c[i][j] for i in [0,1] for j in [2,3])
    acc=exact/n; parent=(exact+within)/n
    return dict(n=n,accuracy=acc,macro_f1=sum(f1)/4,balanced_accuracy=sum(rec)/4,
                parent_accuracy=parent,hF1=(acc+parent)/2,
                malignant_recall=1-fn/(supports[2]+supports[3]),
                specificity=1-fp/(supports[0]+supports[1]),MC_recall=rec[3],
                exact=exact,within_parent=within,cross_parent=fn+fp,FN=fn,FP=fp,
                class_f1=f1,class_recall=rec,confusion=c,
                weights={str(w):{'H':w*parent+(1-w)*acc,'BH':w*sum(pre)/4+(1-w)*sum(rec)/4}
                         for w in [.2,.3,.5,.7,.8]})

def holm(rows):
    ranked=sorted(rows,key=lambda r:float(r['p']))
    adjusted=0.0;out=[]
    for i,r in enumerate(ranked):
        adjusted=max(adjusted,min(1,float(r['p'])*(len(ranked)-i)))
        out.append({'policy':r['policy'],'test':r['test'],'delta':float(r['delta']),
                    'p':float(r['p']),'shortlist_holm_p':adjusted,'pass':adjusted<=.05})
    return out

def main():
    a=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--archives',nargs='+',type=Path,required=True)
    a.add_argument('--out',type=Path,default=Path('audit_results.json'))
    args=a.parse_args()
    names=['BUS_T06_Hybrid_Bagging_Final_Analysis.zip','BUS_M4_Backbone_Ensemble_Analysis.zip',
           'BUS_M4_Hierarchy_Optimization_Analysis.zip','BUS_M4_Statistical_Validation_Analysis.zip']
    paths=[locate(args.archives,n) for n in names]
    out={'scope':'Saved predictions only; image-level measurements, no new raw test image access, test inference, model selection, or weight verification. MC always means metaplastic carcinoma (leaf index 3).',
         'archives':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    rows=read_rows(paths[0],'hybrid_predictions.csv')
    for role in ['validation','test']:
        r=[x for x in rows if x['role']==role]
        y=[int(x['leaf']) for x in r]
        p=[2+int(float(x['M'])>=.5) if float(x['S'])>=.5 else int(float(x['B'])>=.5) for x in r]
        assert p==[int(x['prediction']) for x in r], f'Hard routing mismatch: {role}'
        out[role]=metrics(y,p)
    rows=read_rows(paths[1],'OOF_key_predictions.csv')
    y=[int(x['leaf']) for x in rows]
    out['OOF_models']={k:metrics(y,[int(x[k]) for x in rows]) for k in [
        'Historical M1-style R18','Base R18/R18/R18 (s42)','Base R34/R34/R34 (s42)',
        'R34 s42 | S/B base | M bag r6','R34 s42 | S/B CE | M base',
        'Final single s42','M3 full 3×3']}
    rows=read_rows(paths[2],'outer_predictions.csv.gz')
    policies=['F1_control','stage_specific','ensemble_222','grid_H_0.70','grid_balanced_cost_1_3_2_3','recall_priority']
    out['M4_controlled']={}
    for k in policies:
        r=[x for x in rows if x['policy']==k]
        assert len(r)==1550 and len({x['sample_id'] for x in r})==1550
        out['M4_controlled'][k]=metrics([int(x['leaf']) for x in r],[int(x['prediction']) for x in r])
    shortlist=read_rows(paths[3],'shortlist_tests.csv')
    results=holm(shortlist)
    out['M5_shortlist_holm']={'exploratory':True,'n_tests':len(results),'correction':'Holm within retrospectively selected shortlist, not confirmatory',
                              'n_pass':sum(x['pass'] for x in results),'results':results}
    full=read_rows(paths[3],'multiplicity.csv')
    out['M4_full_holm_resolution']={'n_tests':len(full),'min_p':1/5001,'first_holm_cutoff':.05/len(full),
                                   'any_pass':any(r['holm_pass'].lower()=='true' for r in full)}
    checks=[(out['OOF_models']['M3 full 3×3']['macro_f1'],.7681089700981597),
            (out['validation']['macro_f1'],.6937710611670829),
            (out['test']['macro_f1'],.6629318311285525),
            (out['test']['hF1'],.8184615384615385),
            (out['M4_controlled']['F1_control']['macro_f1'],.6928934960876225)]
    assert all(math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-10) for x,y in checks),'Reported metric mismatch'
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8')
    for role,m in [('OOF',out['OOF_models']['M3 full 3×3']),('Validation',out['validation']),('Internal test',out['test'])]:
       print(f'{role:14} n={m["n"]:4}  macro F1={m["macro_f1"]:.4f}  hF1={m["hF1"]:.4f}  accuracy={m["accuracy"]:.2%}')
    print(f'Shortlist: {out["M5_shortlist_holm"]["n_pass"]}/{len(results)} adjusted tests pass. Exploratory only.')
    print('Selected archived metrics verified. Output:',args.out)
if __name__=='__main__': main()
