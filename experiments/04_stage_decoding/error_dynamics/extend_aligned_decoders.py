"""Attach matched saved 2-ms EEGNet/CNN–BiLSTM predictions to the R6 explorer."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'src/eeg_kinematics/paths.py').is_file())
REFERENCE=ROOT/'outputs/timing-alignment-population-gpu-20261028T133000Z'
ADDED=ROOT/'outputs/timing-decoder-preferences-p1-p12-20261111T113206Z/heldout'


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def extend(out):
    assert read(out/'verification.json')['status']=='passed'
    assert read(ADDED/'verification.json')['status']=='passed'
    data=read(out/'report_data.json')
    reference=read(REFERENCE/'results.json')['participant_results']
    models=[('eegnet_regression','EEGNet'),('cnn_bilstm','CNN–BiLSTM')]
    records={};hashes={}
    for person in [f'P{i}' for i in range(1,13)]:
        params=reference[person]['scaling']
        center,scale=[np.array(params[k]) for k in ('target_mean','target_scale')]
        with np.load(REFERENCE/person/'ridge_gap1_predictions.npz') as baseline:
            original_truth=baseline['y_true'].copy()
            original_targets=baseline['target_sample_index'].copy()
            original_series=baseline['series_id'].copy()
        pieces=[]
        meta=read(ADDED/person/'test.json')
        for model,_ in models:
            path=ADDED/person/f'{model}_2ms_test.npz'
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest==meta[model]['2']['sha256']
            hashes[f'{person}/{path.name}']=digest
            with np.load(path) as z:
                np.testing.assert_array_equal(z['target_sample_index'],original_targets)
                np.testing.assert_array_equal(z['series_id'],original_series)
                np.testing.assert_array_equal(z['y_true'],original_truth)
                pieces.append((z['target_sample_index'].copy(),z['series_id'].copy(),z['y_true']*scale+center,z['y_pred']*scale+center))
        for trial in [t for t in data['trials'] if t['participant']==person]:
            targets=np.array(trial['targets'])
            obs=np.array(trial['rows'],dtype=float)[:,3:6]
            predictions=[]
            for idx,series,y,pred in pieces:
                at=np.searchsorted(idx,targets)
                np.testing.assert_array_equal(idx[at],targets)
                assert np.all(series[at]==trial['series'])
                np.testing.assert_allclose(y[at],obs,atol=6e-7,rtol=1e-6)
                predictions.append(pred[at])
            records[f'{person}/{trial["series"]}/{trial["trial"]}']=np.round(np.column_stack(predictions),6).tolist()
        print('ADDED',person,flush=True)
    result=dict(decoders=[dict(label=label,offsets=[28+3*i],seeds=1) for i,(_,label) in enumerate(models)],trials=records)
    path=out/'additional_predictions.json'
    path.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
    receipt=dict(status='passed',participants=12,arrays=24,trials=len(records),targets=sum(len(r) for r in records.values()),
                 matched_target_indices=True,matched_series=True,matched_observations=True,prediction_sha256=hashes,
                 payload_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),models_fitted=0)
    (out/'additional_decoder_verification.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    extend(parser.parse_args().output.resolve())
