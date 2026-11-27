"""Independent references for the selected-pair timeline correlation summaries."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'src/eeg_kinematics/paths.py').is_file())
RUN=ROOT/'outputs/r6-aligned-dynamics-population-20261127'


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def summarize(trials,quantity,component='X',error='X',offsets=(6,),signed=False,predicted=False):
    results=[]
    for t in trials:
        r=np.array(t['rows'],dtype=float)
        estimates=[];count=0
        for offset in offsets:
            if quantity=='Curvature':x=r[:,27]
            else:
                origin=(offset if predicted else 3) if quantity=='Position' else {'Velocity':18,'Acceleration':21,'Jerk':24}[quantity]
                x=np.linalg.norm(r[:,origin:origin+3],axis=1) if component=='Magnitude' else r[:,origin+'XYZ'.index(component)]
            residual=r[:,offset:offset+3]-r[:,3:6]
            y=np.linalg.norm(residual,axis=1) if error=='Euclidean' else residual[:,'XYZ'.index(error)]
            if not signed and error!='Euclidean':y=np.abs(y)
            finite=np.isfinite(x)&np.isfinite(y);count=int(finite.sum())
            if count<6:break
            a,b=rankdata(x[finite]),rankdata(y[finite])
            if np.ptp(a)==0 or np.ptp(b)==0:break
            estimates.append(float(np.corrcoef(a,b)[0,1]))
        if len(estimates)==len(offsets):results.append((t['participant'],t['series'],float(np.mean(estimates)),count))
    people=[]
    for person in sorted({r[0] for r in results}):
        series=[]
        for run in sorted({r[1] for r in results if r[0]==person}):series.append(np.mean([r[2] for r in results if r[:2]==(person,run)]))
        people.append(np.mean(series))
    return dict(rho=float(np.mean(people)) if people else None,trials=len(results),participants=len(people),targets=sum(r[3] for r in results))


def main():
    data=read(RUN/'report_data.json');added=read(RUN/'additional_predictions.json');trials=data['trials']
    for t in trials:
        for row,extra in zip(t['rows'],added['trials'][f'{t["participant"]}/{t["series"]}/{t["trial"]}']):row.extend(extra)
    cases={q:summarize(trials,q) for q in ['Position','Velocity','Acceleration','Jerk','Curvature']}
    cases['Velocity Z vs error Y']=summarize(trials,'Velocity','Z','Y')
    cases['Velocity magnitude vs Euclidean']=summarize(trials,'Velocity','Magnitude','Euclidean')
    cases['Predicted position X']=summarize(trials,'Position',predicted=True)
    cases['Signed velocity X']=summarize(trials,'Velocity',signed=True)
    single=[t for t in trials if (t['participant'],t['series'],t['trial'])==('P1',8,2)]
    cases['Single CNN']=summarize(single,'Velocity',offsets=(9,12,15))
    cases['Cohort CNN']=summarize(trials,'Velocity',offsets=(9,12,15))
    cases['Cohort EEGNet']=summarize(trials,'Velocity',offsets=(28,))
    cases['Cohort CNN–BiLSTM']=summarize(trials,'Velocity',offsets=(31,))
    destination=RUN/'timeline_correlation_reference.json'
    destination.write_text(json.dumps(dict(status='independent_reference',method='Whole-trial Spearman; seeds then trials, series, participants equally',cases=cases),indent=2,allow_nan=False)+'\n')
    print('INDEPENDENT TIMELINE PAIRS',len(cases))


if __name__=='__main__':main()
