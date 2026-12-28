"""Fast vectorized preprocessing and batched ONNX inference; no pandas required."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from .config import ROOT

# Names and order come from the original trained-model JSON artifacts.
MODEL_INFO = {
    'drilling': ('artifacts/random_forest_activity.onnx', 'artifacts/feature_columns.json', 'artifacts/class_mapping.json'),
    'casing_trip': ('artifacts-ct/casing_trip_rf.onnx', 'artifacts-ct/feature_casing.json', 'artifacts-ct/class_casing_trip.json'),
}

# Preserve the original drilling feature engineering exactly.
BASE_COLUMNS = {
    'drilling': ('mudflowin', 'rpm', 'woba', 'hookload', 'torqa', 'blockpos', 'bitdepth', 'md'),
    'casing_trip': ('speeddown', 'speedup', 'stppress', 'mudflowin', 'hookload', 'blockpos'),
}


class InvalidSensorRecord(ValueError):
    pass


def validate_sensor(record: dict[str, Any], mode: str) -> dict[str, float]:
    """Validate required model features instead of silently defaulting missing values to 0."""
    if not isinstance(record, dict):
        raise InvalidSensorRecord('Sensor record must be an object')
    cleaned = {}
    for key in BASE_COLUMNS[mode]:
        raw = record.get(key)
        if key == 'hookload' and raw is None:
            raw = record.get('hklda')
        if raw is None or isinstance(raw, bool):
            raise InvalidSensorRecord(f'Missing or invalid sensor field: {key}')
        try:
            number = float(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise InvalidSensorRecord(f'Sensor field {key} must be numeric') from exc
        if not math.isfinite(number):
            raise InvalidSensorRecord(f'Sensor field {key} must be finite')
        cleaned[key] = number
    # Preserve optional numeric source fields, used for troubleshooting and history.
    for key in ('rop', 'stppress', 'bitdepth', 'md', 'speeddown', 'speedup', 'rpm', 'woba', 'torqa'):
        if key not in cleaned and record.get(key) is not None:
            try:
                value = float(record[key])
                if math.isfinite(value):
                    cleaned[key] = value
            except (TypeError, ValueError, OverflowError):
                pass
    return cleaned


def feature_matrix(rows: list[dict[str, Any]], mode: str, columns: list[str]) -> tuple[np.ndarray, list[dict[str, float]]]:
    clean = [validate_sensor(row, mode) for row in rows]
    if not clean:
        raise InvalidSensorRecord('Send at least one sensor record')
    if mode == 'drilling':
        # Original implementation: rpm > 0 & woba > 0, rpm == 0, bitdepth == md.
        engineered = [dict(row, **{
            'rotary_drilling_signal': int(row['woba'] > 0 and row['rpm'] > 0),
            'slide_drilling_signal': int(row['rpm'] == 0),
            'other_activity_signal': int(row['bitdepth'] == row['md']),
            'Hookload': row['hookload'],
        }) for row in clean]
    else:
        # Original casing feature JSON is named 'hklda', while Laravel canonical field is 'hookload'.
        engineered = [dict(row, hklda=row['hookload']) for row in clean]
    try:
        features = np.asarray([[row[column] for column in columns] for row in engineered], dtype=np.float32)
    except KeyError as exc:
        raise InvalidSensorRecord(f'Model feature not supported: {exc.args[0]}') from exc
    if not np.isfinite(features).all():
        raise InvalidSensorRecord('Model input contains non-finite or out-of-range values')
    return np.ascontiguousarray(features), clean


def probabilities_to_dict(raw: Any) -> dict[int, float]:
    if isinstance(raw, dict):
        return {int(key): float(value) for key, value in raw.items()}
    arr = np.asarray(raw).reshape(-1)
    return {i: float(value) for i, value in enumerate(arr)}


class ONNXPredictor:
    def __init__(self, threads: int = 2):
        # Imported here so module can be unit tested with a lightweight fake session.
        import onnxruntime as ort
        self.sessions = {}
        self.columns = {}
        self.labels = {}
        self.input_names = {}
        for mode, (model_path, features_path, mapping_path) in MODEL_INFO.items():
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(str(ROOT / model_path), sess_options=options, providers=['CPUExecutionProvider'])
            self.sessions[mode] = session
            self.columns[mode] = json.loads((ROOT / features_path).read_text(encoding='utf-8'))
            mapping = json.loads((ROOT / mapping_path).read_text(encoding='utf-8'))
            self.labels[mode] = {index: label for index, label in enumerate(mapping['classes'])}
            self.input_names[mode] = session.get_inputs()[0].name

    def predict(self, mode: str, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if mode not in MODEL_INFO:
            raise ValueError(f'Unsupported mode: {mode}')
        matrix, _ = feature_matrix(records, mode, self.columns[mode])
        outputs = self.sessions[mode].run(None, {self.input_names[mode]: matrix})
        codes = np.asarray(outputs[0]).reshape(-1)
        raw_probabilities = outputs[1]
        if len(codes) != len(records) or len(raw_probabilities) != len(records):
            raise RuntimeError('ONNX prediction output length differs from input batch length')
        results = []
        for code, prob in zip(codes, raw_probabilities):
            probabilities = probabilities_to_dict(prob)
            predicted = int(code)
            confidence = float(max(probabilities.values())) if probabilities else 0.0
            confidence_level = 'High' if confidence >= 0.8 else 'Medium' if confidence >= 0.6 else 'Low'
            results.append({
                'prediction_code': predicted,
                'prediction_label': self.labels[mode].get(predicted, str(predicted)),
                'confidence': round(confidence, 6),
                'confidence_level': confidence_level,
                'probabilities': {self.labels[mode].get(k, str(k)): round(float(v), 6) for k, v in probabilities.items()},
            })
        return results
