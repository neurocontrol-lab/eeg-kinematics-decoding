"""Independent nested-bin correlation fixtures for the standalone R6 viewer."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'src/eeg_kinematics/paths.py').is_file())
RUN=ROOT/'outputs/r6-aligned-dynamics-population-20261127'


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def average(values):
    a=np.asarray(values,dtype=float)
    count=np.isfinite(a).sum(axis=0)
    return np.divide(np.nansum(a,axis=0),count,out=np.full(a.shape[1:],np.nan),where=count>0)

def coefficients(rows,offsets,q=18,stage=None,cuts=None):
    r=np.asarray(rows,dtype=float)
    if stage is not None:r=r[r[:,1]==stage]
    x=r[:,q:q+3]
    errors=[r[:,o:o+3]-r[:,3:6] for o in offsets]
    observed_magnitude=np.linalg.norm(x,axis=1)
    error_magnitude=np.mean([np.linalg.norm(e,axis=1) for e in errors],axis=0)
    ob=np.searchsorted(cuts[0],observed_magnitude,side='right')
    eb=np.searchsorted(cuts[1],error_magnitude,side='right')
    result=np.full((9,9),np.nan);support=np.zeros((9,9),dtype=int)
    for row in range(9):
        for col in range(9):
            keep=(ob==row//3)&(eb==col//3)
            n=int(keep.sum());support[row,col]=n
            if n<6:continue
            vx=rankdata(x[keep,row%3]);rho=[]
            for e in errors:
                ve=rankdata(np.abs(e[keep,col%3]))
                if np.ptp(vx)==0 or np.ptp(ve)==0:break
                rho.append(np.corrcoef(vx,ve)[0,1])
            if len(rho)==len(offsets):result[row,col]=np.mean(rho)
    return result,support


def fixtures():
    data=read(RUN/'report_data.json');added=read(RUN/'additional_predictions.json')
    trials=data['trials']
    for t in trials:
        for row,pred in zip(t['rows'],added['trials'][f'{t["participant"]}/{t["series"]}/{t["trial"]}']):row.extend(pred)
    results={}
    for name,offsets in [('Ridge',[6]),('CNN + ELU',[9,12,15]),('EEGNet',[28]),('CNN–BiLSTM',[31])]:
        by_person=[];all_support=[];single=None;cuts_by_person={}
        for person in [f'P{i}' for i in range(1,13)]:
            ts=[t for t in trials if t['participant']==person]
            r=np.concatenate([t['rows'] for t in ts]).astype(float)
            cuts=[np.quantile(np.linalg.norm(r[:,18:21],axis=1),[1/3,2/3]),np.quantile(np.mean([np.linalg.norm(r[:,o:o+3]-r[:,3:6],axis=1) for o in offsets],axis=0),[1/3,2/3])]
            cuts_by_person[person]=[c.tolist() for c in cuts]
            series=[]
            for s in (8,9):
                estimates=[]
                for t in [t for t in ts if t['series']==s]:
                    coef,n=coefficients(t['rows'],offsets,cuts=cuts)
                    estimates.append(coef);all_support.append(np.isfinite(coef).astype(int))
                    if (person,s,t['trial'])==('P1',8,2):single=coef
                series.append(average(estimates))
            by_person.append(average(series))
        results[name]=dict(cohort=average(by_person).tolist(),trial=single.tolist(),trials=np.sum(all_support,axis=0).tolist(),cuts=cuts_by_person)
        print('INDEPENDENT BIN FIXTURE',name,flush=True)
    def plain(x):
        if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
        if isinstance(x,list):return [plain(v) for v in x]
        if isinstance(x,float) and not np.isfinite(x):return None
        return x
    (ROOT/'tmp/r6_nested_fixtures.json').write_text(json.dumps(plain(results),allow_nan=False)+'\n')


if __name__=='__main__':fixtures()
