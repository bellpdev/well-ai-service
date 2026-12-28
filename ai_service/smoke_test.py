"""Verify actual ONNX models execute with representative simulator payloads."""
from __future__ import annotations

from .config import Settings
from .inference import ONNXPredictor

DRILLING = {'md': 872.01, 'bitdepth': 525.5, 'hookload': 110,
            'mudflowin': 100, 'rpm': 80, 'torqa': 10, 'woba': 5, 'blockpos': 14,
            'rop': 5, 'stppress': 800}
CASING = {'md': 872.01, 'bitdepth': 525.5, 'hklda': 110,
          'mudflowin': 0, 'speedup': 0, 'speeddown': 7, 'blockpos': 14, 'stppress': 0}


def main():
    predictor = ONNXPredictor(Settings().model_threads)
    for mode, example in [('drilling', DRILLING), ('casing_trip', CASING)]:
        result = predictor.predict(mode, [example])[0]
        assert 0 <= result['confidence'] <= 1
        print(f"{mode}: label={result['prediction_label']}, confidence={result['confidence']}")
    print('Both original ONNX models loaded and inferred successfully')


if __name__ == '__main__':
    main()
