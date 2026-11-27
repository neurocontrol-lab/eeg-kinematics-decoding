"""Independently verify saved targets, seed predictions, motion, metadata and UI fixtures."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat
from scipy.signal import savgol_filter
from scipy.stats import rankdata

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'src/eeg_kinematics/paths.py').is_file())
sys.path.insert(0,str(ROOT/'src'))
from eeg_kinematics.paths import REDUCED_DATA_DIR, RAW_DATA_DIR
SOURCE=ROOT/'outputs/timing-alignment-population-gpu-20261028T133000Z'
EVENTS=['LEDOn','tHandStart','tFirstDigitTouch','tBothStartLoadPhase','tLiftOff','LEDOff','tReplace','tBothReleased','tHandStop']


def load(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def average(a):
    a=np.asarray(a,dtype=float)
    return np.divide(np.nansum(a,axis=0),np.isfinite(a).sum(axis=0),out=np.full(a.shape[1:] or (),np.nan),where=np.isfinite(a).sum(axis=0)>0)


def corr(t,offset=6):
    r=np.array(t['rows'],dtype=float)
    e=r[:,offset:offset+3]-r[:,3:6]
    y=np.column_stack([np.abs(e),np.linalg.norm(e,axis=1)])
    x=np.column_stack([r[:,18:27],*[np.linalg.norm(r[:,i:i+3],axis=1) for i in (18,21,24)],r[:,27]])
    out=np.full((13,4),np.nan)
    for i in range(13):
        for j in range(4):
            mask=np.isfinite(x[:,i])&np.isfinite(y[:,j])
            if mask.sum()<6:continue
            a,b=rankdata(x[mask,i]),rankdata(y[mask,j])
            if np.ptp(a)>0 and np.ptp(b)>0:out[i,j]=np.corrcoef(a,b)[0,1]
    return out


def plain(x):
    if isinstance(x,np.ndarray):return plain(x.tolist())
    if isinstance(x,list):return [plain(v) for v in x]
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,float) and not np.isfinite(x):return None
    return x


def verify(out):
    data=load(out/'report_data.json')
    manifest=load(out/'source_manifest.json')
    assert len(data['trials'])==804
    assert sum(len(t['rows']) for t in data['trials'])==36811
    keys=[(t['participant'],t['series'],t['trial']) for t in data['trials']]
    assert len(set(keys))==804
    with (ROOT/'outputs/condition-audit-20261014T115618Z/trial_conditions.csv').open(encoding='utf-8-sig',newline='') as f:
        audit={(r['participant'],int(r['run']),int(r['trial'])):r for r in csv.DictReader(f)}
    reference=load(SOURCE/'results.json')['participant_results']
    profiles,corrs={},{}
    for n in range(1,13):
        person=f'P{n}'
        kin=loadmat(REDUCED_DATA_DIR/f'kin_{person}.mat',variable_names=['kin'])['kin'].astype(float)
        p=loadmat(RAW_DATA_DIR/person/f'{person}_AllLifts.mat',squeeze_me=True,struct_as_record=False)['P']
        cols={str(c):i for i,c in enumerate(p.ColNames)}
        meta=reference[person]
        center,scale=[np.array(meta['scaling'][k]) for k in ('target_mean','target_scale')]
        fits=[]
        for fit in ('ridge_gap1','cnn_elu_gap1_seed42','cnn_elu_gap1_seed43','cnn_elu_gap1_seed44'):
            path=SOURCE/person/f'{fit}_predictions.npz'
            assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['predictions'][f'{person}/{path.name}']
            with np.load(path) as z:
                fits.append((z['target_sample_index'].copy(),z['series_id'].copy(),z['y_pred']*scale+center))
        for series in (8,9):
            lo,hi=meta['series_bounds'][str(series)]
            native=kin[lo:hi]
            d=[savgol_filter(native,41,3,deriv=j,delta=.002,axis=0,mode='interp') for j in (1,2,3)]
            speed=np.linalg.norm(d[0],axis=1)
            curvature=np.full(len(speed),np.nan)
            mask=speed>.02
            curvature[mask]=np.linalg.norm(np.cross(d[0][mask],d[1][mask]),axis=1)/speed[mask]**3
            offsets=[]
            rows=p.AllLifts[p.AllLifts[:,cols['Run']]==series]
            for t in [t for t in data['trials'] if t['participant']==person and t['series']==series]:
                r=np.array(t['rows'],dtype=float)
                targets=np.array(t['targets'])
                local=targets-lo
                assert np.all((local>=40)&(local<hi-lo-40))
                np.testing.assert_allclose(r[:,3:6],kin[targets],atol=5.01e-7,rtol=0)
                np.testing.assert_allclose(r[:,0],(targets-t['start_sample'])/500,atol=5.01e-7,rtol=0)
                for i,(idx,ids,pred) in enumerate(fits):
                    at=np.searchsorted(idx,targets)
                    np.testing.assert_array_equal(idx[at],targets)
                    assert np.all(ids[at]==series)
                    np.testing.assert_allclose(r[:,6+3*i:9+3*i],pred[at],atol=5.01e-7,rtol=0)
                np.testing.assert_allclose(r[:,18:27],np.column_stack([a[local] for a in d]),atol=5.01e-7,rtol=0)
                np.testing.assert_allclose(r[:,27],curvature[local],atol=5.01e-7,rtol=0,equal_nan=True)
                row=rows[t['trial']-1]
                events=np.array([row[cols[e]] for e in EVENTS])
                expected=events-events[0]
                offsets.append(row[cols['StartTime']]+events[0]-(t['start_sample']-lo)/500)
                for st,b in enumerate(t['bounds']):
                    if b is None:continue
                    np.testing.assert_allclose(b,expected[st:st+2],atol=.00201,rtol=0)
                    use=r[:,1]==st
                    assert np.all((r[use,0]>=b[0]-1e-6)&(r[use,0]<b[1]+1e-6))
                    np.testing.assert_allclose(r[use,2],st+(r[use,0]-b[0])/(b[1]-b[0]),atol=5.01e-7,rtol=0)
                info=audit[person,series,t['trial']]
                assert t['weight']==int(info['weight_grams']) and t['surface']==info['surface_label']
                assert t['history']==('First trial' if not info['previous_weight_code'] else 'Switch' if info['weight_changed']=='True' else 'Repeat')
                assert t['surface_history']==('First trial' if not info['previous_surface_code'] else 'Switch' if info['surface_changed']=='True' else 'Repeat')
                profile=np.full((96,3),np.nan)
                bins=np.minimum(95,np.floor(r[:,2]*12).astype(int))
                for b in np.unique(bins):profile[b]=r[bins==b,3:6].mean(axis=0)
                profiles[tuple([person,series,t['trial']])]=profile
                corrs[tuple([person,series,t['trial']])]=corr(t)
            assert np.ptp(offsets)<.00201
        print('VERIFIED',person,flush=True)
    # Independent equal-trial -> equal-series -> equal-participant aggregates.
    cohort_profiles,cohort_correlations=[],[]
    for n in range(1,13):
        person=f'P{n}'
        pp,cc=[],[]
        for series in (8,9):
            group=[k for k in profiles if k[:2]==(person,series)]
            pp.append(average([profiles[k] for k in group]))
            cc.append(average([corrs[k] for k in group]))
        cohort_profiles.append(average(pp));cohort_correlations.append(average(cc))
    fixtures=dict(cohort_observed=average(cohort_profiles),cohort_ridge_absolute_correlations=average(cohort_correlations),
                  trial='P1/8/2',trial_ridge_absolute_correlations=corrs['P1',8,2])
    (ROOT/'tmp/r6_browser_fixtures.json').write_text(json.dumps(plain(fixtures),allow_nan=False)+'\n')
    result=dict(status='passed',participants=12,series=24,trials=804,targets=36811,seed_prediction_arrays=48,
                checked='Saved target identity, predictions, native derivatives, curvature, phase bounds, audit conditions and independent aggregation fixtures',
                payload_sha256=hashlib.sha256((out/'report_data.json').read_bytes()).hexdigest())
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    (out/'pipeline_status.json').write_text(json.dumps(dict(status='verified',participants=12,trials=804,targets=36811))+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    verify(parser.parse_args().output.resolve())
