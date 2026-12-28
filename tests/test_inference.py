from pathlib import Path
import numpy as np
import pytest

from ai_service.inference import (InvalidSensorRecord, ONNXPredictor,
                                  feature_matrix, probabilities_to_dict)
from ai_service.config import ROOT


DRILLING = {
    'id': 1, 'well_id': 1, 'activity_type': 'drilling', 'md': 50, 'bitdepth': 50,
    'hookload': 80.4, 'rpm': 60, 'woba': 10, 'torqa': 5, 'blockpos': 12,
    'mudflowin': 100, 'rop': 8, 'stppress': 500,
}
CASING = {
    'id': 2, 'well_id': 1, 'activity_type': 'casing_trip', 'md': 100, 'bitdepth': 98,
    'hklda': 110, 'speedup': 4, 'speeddown': 0, 'stppress': 0,
    'mudflowin': 0, 'blockpos': 17,
}


def test_original_drilling_feature_order_and_engineering():
    features = ['mudflowin', 'rpm', 'woba', 'rotary_drilling_signal',
                'slide_drilling_signal', 'other_activity_signal', 'Hookload', 'torqa', 'blockpos']
    matrix, clean = feature_matrix([DRILLING, {**DRILLING, 'rpm': 0, 'woba': 0}], 'drilling', features)
    assert matrix.shape == (2, 9)
    assert matrix.dtype == np.float32
    assert matrix[0].tolist() == pytest.approx([100, 60, 10, 1, 0, 1, 80.4, 5, 12])
    assert matrix[1, 3:6].tolist() == [0, 1, 1]
    assert clean[0]['hookload'] == 80.4


def test_casing_hookload_alias_and_original_features():
    matrix, clean = feature_matrix([CASING], 'casing_trip',
                                   ['speeddown', 'speedup', 'stppress', 'mudflowin', 'hklda', 'blockpos'])
    # The model file's JSON requires 'hklda'; normalization should accept alias and supply that name.
    assert matrix.shape == (1, 6)
    assert matrix[0].tolist() == pytest.approx([0, 4, 0, 0, 110, 17])


def test_missing_nonfinite_not_silently_zero():
    with pytest.raises(InvalidSensorRecord, match='hookload'):
        feature_matrix([{k: v for k, v in DRILLING.items() if k != 'hookload'}], 'drilling', ['Hookload'])
    with pytest.raises(InvalidSensorRecord, match='finite'):
        feature_matrix([{**DRILLING, 'rpm': 'NaN'}], 'drilling', ['rpm'])


def test_batch_model_runs_once(monkeypatch):
    class FakeSession:
        def __init__(self):
            self.calls = 0
        def run(self, names, feed):
            self.calls += 1
            assert feed['features'].shape == (2, 9)
            return np.array([0, 2]), [{0: .9, 1: .1}, {0: .1, 2: .9}]
    class Empty: pass
    p = ONNXPredictor.__new__(ONNXPredictor)
    sess = FakeSession()
    p.sessions = {'drilling': sess}
    p.columns = {'drilling': ['mudflowin', 'rpm', 'woba', 'rotary_drilling_signal',
                              'slide_drilling_signal', 'other_activity_signal', 'Hookload', 'torqa', 'blockpos']}
    p.input_names = {'drilling': 'features'}
    p.labels = {'drilling': {0: 'Rotary Drilling', 1: 'Slide Drilling', 2: 'Reaming'}}
    result = p.predict('drilling', [DRILLING, DRILLING])
    assert sess.calls == 1
    assert result[0]['prediction_label'] == 'Rotary Drilling'
    assert result[1]['prediction_label'] == 'Reaming'
    assert result[0]['confidence'] == 0.9


def test_artifacts_present_and_feature_config():
    for rel in ('artifacts/random_forest_activity.onnx', 'artifacts-ct/casing_trip_rf.onnx',
                'artifacts/feature_columns.json', 'artifacts-ct/feature_casing.json'):
        assert (ROOT / rel).is_file()
    assert probabilities_to_dict([.2, .8]) == {0: .2, 1: .8}
