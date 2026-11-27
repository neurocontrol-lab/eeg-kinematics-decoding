"""Independent strongest-|rho| references for descriptive timeline defaults."""
import importlib.util
import json
from pathlib import Path

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'src/eeg_kinematics/paths.py').is_file())
RUN=ROOT/'outputs/r6-aligned-dynamics-population-20261127'
spec=importlib.util.spec_from_file_location('pairs',Path(__file__).with_name('verify_timeline_correlations.py'))
pairs=importlib.util.module_from_spec(spec);spec.loader.exec_module(pairs)


def main():
    data=pairs.read(RUN/'report_data.json');added=pairs.read(RUN/'additional_predictions.json');trials=data['trials']
    for t in trials:
        for row,extra in zip(t['rows'],added['trials'][f'{t["participant"]}/{t["series"]}/{t["trial"]}']):row.extend(extra)
    result={}
    scopes=[('Cohort Ridge',trials,(6,)),('Single CNN',[t for t in trials if (t['participant'],t['series'],t['trial'])==('P1',8,2)],(9,12,15))]
    for name,selected,offsets in scopes:
        result[name]={}
        for quantity in ('Position','Velocity','Acceleration','Jerk','Curvature'):
            candidates=[]
            for component in (['Scalar'] if quantity=='Curvature' else ['X','Y','Z','Magnitude']):
                for error in ('X','Y','Z','Euclidean'):
                    metric=pairs.summarize(selected,quantity,component,error,offsets)
                    candidates.append(dict(component=component,error_component=error,**metric))
            best=None
            for candidate in candidates:
                if candidate['rho'] is not None and (best is None or abs(candidate['rho'])>abs(best['rho'])+1e-12):best=candidate
            result[name][quantity]=dict(best=best,candidates=len(candidates))
            print('MAX CHECK',name,quantity,flush=True)
    (RUN/'automatic_pair_reference.json').write_text(json.dumps(dict(status='independent_reference',selection='largest absolute mean within-trial Spearman rho; current observed signal, error representation and filters',scopes=result),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
