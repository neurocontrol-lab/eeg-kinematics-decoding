"""Prepare the R6 population aligned-trace explorer without model fitting."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'src/eeg_kinematics/paths.py').is_file())
sys.path.insert(0, str(ROOT / 'src'))
from eeg_kinematics.error_dynamics import derivatives
from eeg_kinematics.paths import RAW_DATA_DIR, REDUCED_DATA_DIR

SOURCE = ROOT / 'outputs/timing-alignment-population-gpu-20261028T133000Z'
FOLLOWUP = ROOT / 'outputs/t1-r6-followup-20261110'
spec = importlib.util.spec_from_file_location('r6_verified_alignment', FOLLOWUP / 'r6_population_followup.py')
aligned = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aligned)
FIELDS = ['seconds', 'stage', 'phase', 'x', 'y', 'z'] + [f'{fit}_{a}' for fit in ('ridge', 'cnn42', 'cnn43', 'cnn44') for a in 'xyz'] + [f'{d}_{a}' for d in ('velocity','acceleration','jerk') for a in 'xyz'] + ['curvature']


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(out):
    if out.exists():
        assert read(out / "pipeline_status.json")["status"] == "prepared", "Refuse to overwrite a running or verified run"
    out.mkdir(exist_ok=True)
    (out / 'pipeline_status.json').write_text('{"status":"running"}\n')
    reference = read(SOURCE / 'results.json')['participant_results']
    for filename in ('verification.json','population_verification.json'):
        assert read(SOURCE / filename)['status'] == 'passed'
    expected = read(FOLLOWUP / 'alignment.json')
    with (ROOT / 'outputs/condition-audit-20261014T115618Z/trial_conditions.csv').open(encoding='utf-8-sig',newline='') as stream:
        audit = {(r['participant'],int(r['run']),int(r['trial'])):r for r in csv.DictReader(stream)}
    payload = dict(fields=FIELDS, trials=[], stages=['Preparation','Reach','Preload','Loading','Lift/hold','Lowering','Release','Return'],
                   bins_per_stage=12, sampling_rate=500, smoothing_samples=41, prediction_stride_ms=128,
                   error_definition='prediction minus observation', curvature_speed_min=0.02)
    receipt, inputs = [], {}
    total = 0
    for number in range(1,13):
        person = f'P{number}'
        meta = reference[person]
        participant = aligned.raw_struct(RAW_DATA_DIR/person/f'{person}_AllLifts.mat','P')
        columns = {str(name):i for i,name in enumerate(participant.ColNames)}
        kin = loadmat(REDUCED_DATA_DIR/f'kin_{person}.mat', variable_names=['kin'])['kin'].astype(float)
        with np.load(SOURCE/person/'split_indices.npz') as split:
            targets, ids = split['test_targets'],split['test_series_ids']
        center,scale=(np.array(meta['scaling'][key]) for key in ('target_mean','target_scale'))
        predictions=[]
        for fit in ('ridge_gap1','cnn_elu_gap1_seed42','cnn_elu_gap1_seed43','cnn_elu_gap1_seed44'):
            path=SOURCE/person/f'{fit}_predictions.npz'
            inputs[f'{person}/{path.name}']=sha(path)
            with np.load(path) as z:
                np.testing.assert_array_equal(targets,z['target_sample_index'])
                np.testing.assert_array_equal(ids,z['series_id'])
                np.testing.assert_allclose(kin[targets],z['y_true']*scale+center,rtol=1e-6,atol=1e-7)
                predictions.append(z['y_pred']*scale+center)
        for series in (8,9):
            lo,hi=meta['series_bounds'][str(series)]
            stage,trial_ids,coverage=aligned.stage_alignment(person,series,hi-lo,participant.AllLifts,columns)
            indices=np.flatnonzero(ids==series)
            local=targets[indices]-lo
            eligible=(local>=40)&(local<hi-lo-40)&(trial_ids[local]>0)
            observed_coverage={**coverage,'targets':len(indices),'trial_targets':int(eligible.sum()),'contributing_trials':int(np.unique(trial_ids[local][eligible]).size)}
            assert observed_coverage==expected[f'{person}/{series}']
            motion=derivatives(kin[lo:hi],41)
            v,a=motion[:,0],motion[:,1]
            speed=np.linalg.norm(v,axis=1)
            curvature=np.full(len(speed),np.nan)
            moving=speed>0.02
            curvature[moving]=np.linalg.norm(np.cross(v[moving],a[moving]),axis=1)/speed[moving]**3
            for trial in np.unique(trial_ids[local][eligible]):
                active=np.flatnonzero(trial_ids==trial)
                start=int(active[0])
                bounds=[]
                for st in range(1,9):
                    at=np.flatnonzero((trial_ids==trial)&(stage==st))
                    bounds.append([int(at[0]),int(at[-1]+1)] if len(at) else None)
                chosen=indices[eligible&(trial_ids[local]==trial)]
                at=targets[chosen]-lo
                st=stage[at]
                phase=np.array([int(s)-1+(int(t)-bounds[int(s)-1][0])/(bounds[int(s)-1][1]-bounds[int(s)-1][0]) for t,s in zip(at,st)])
                matrix=np.column_stack([(at-start)/500,st-1,phase,kin[targets[chosen]],*[pred[chosen] for pred in predictions],motion[at].reshape(len(at),9),curvature[at]])
                rows=[[round(float(value),6) if np.isfinite(value) else None for value in row] for row in matrix]
                info=audit[person,series,int(trial)]
                history='First trial' if not info['previous_weight_code'] else ('Switch' if info['weight_changed']=='True' else 'Repeat')
                surface_history='First trial' if not info['previous_surface_code'] else ('Switch' if info['surface_changed']=='True' else 'Repeat')
                payload['trials'].append(dict(participant=person,series=series,trial=int(trial),weight=int(info['weight_grams']),surface=info['surface_label'],history=history,
                    surface_history=surface_history,previous_weight={'1':165,'2':330,'4':660}.get(info['previous_weight_code']),
                    bounds=[[(b[0]-start)/500,(b[1]-start)/500] if b else None for b in bounds],
                    start_sample=lo+start,targets=targets[chosen].tolist(),
                    duration=(int(active[-1])+1-start)/500,rows=rows))
                total+=len(rows)
            receipt.append(dict(participant=person,series=series,**observed_coverage))
        print(f'PREPARED {person}: {sum(t["participant"]==person for t in payload["trials"])} trials',flush=True)
        del kin,motion,predictions
    assert total==sum(r['trial_targets'] for r in expected.values())==36811
    assert len(payload['trials'])==804
    assert {t['surface'] for t in payload['trials']}=={'sandpaper'}
    (out/'report_data.json').write_text(json.dumps(payload,separators=(',',':'),allow_nan=False)+'\n',encoding='utf-8')
    (out/'coverage.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    (out/'source_manifest.json').write_text(json.dumps(dict(predictions=inputs,runner_sha256=sha(Path(__file__)),alignment_sha256=sha(FOLLOWUP/'r6_population_followup.py')),indent=2)+'\n')
    (out/'pipeline_status.json').write_text(json.dumps(dict(status='prepared',participants=12,trials=804,targets=total))+'\n')
    print('PREPARED',out.name,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    build(parser.parse_args().output.resolve())
