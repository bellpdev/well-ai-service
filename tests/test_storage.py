from ai_service.storage import PredictionStore


def test_cursor_prediction_atomic_idempotence(tmp_path):
    store = PredictionStore(tmp_path / 'test.sqlite3')
    assert store.cursor(1) == 0
    record = {
        'sensor_log_id': 10, 'mode': 'drilling', 'well_name': 'A',
        'source_recorded_at': '2026-10-13 17:00:00', 'prediction_code': 0,
        'prediction_label': 'Rotary Drilling', 'confidence': .95,
        'confidence_level': 'High', 'probabilities': {'Rotary Drilling': .95},
        'input_data': {'rpm': 70.0},
    }
    assert store.write_page(1, 10, [record]) == 1
    assert store.write_page(1, 10, [record]) == 0
    assert store.write_page(1, 5, []) == 0
    assert store.cursor(1) == 10
    assert store.cursor(2) == 0
    assert store.latest(1)['input_data']['rpm'] == 70.0
    assert store.stats() == {'predictions': 1, 'synced_wells': 1}
    assert len(store.history(1, 'drilling')) == 1
    assert store.history(1, after_id=100) == []
    assert store.history(1, before_id=1) == []
