# AI Activity Simulator v3 — FastAPI + Laravel + APScheduler

AI Service **siap dikonfigurasi dan dijalankan secara lokal** untuk prediksi aktivitas *drilling* dan *casing trip* dari **Laravel Sensor Realtime Simulator Enhanced**. Menggunakan **dua model ONNX asli** dari project AI sebelumnya; tidak melatih ulang model.

## Jawaban cepat: history itu dari mana?

`GET /api/v1/predictions` **membaca database AI lokal** (`data/predictions.sqlite3`), bukan mengambil ulang history Laravel atau memprediksi saat GET. Record tercipta dari:

- `POST /api/v1/wells/{well_id}/sync`: sinkronisasi satu well.
- `POST /api/v1/sync-all`: sinkronisasi semua well yang dipilih / semua well aktif.
- `python -m ai_service.scheduler`: APScheduler menjalankan `sync_all` **setiap 60 detik** (opsional satu kali saat startup).

`POST /api/v1/predict/activity` dan `/api/v1/predict/casing` **tidak menyimpan history**. Jika sudah pernah sync, hasilnya tetap ada sesudah FastAPI restart karena SQLite menyimpan data di disk. Riwayat diidentifikasi oleh `well_id`, `sensor_log_id`, `source_recorded_at`, dan `created_at`.

## Alur tanpa memasukkan record manual

```text
Laravel simulator :8000
  GET /api/wells?status=active&per_page=100    -> daftar semua well aktif
  GET /api/wells/{id}/sensor/latest            -> 1 sensor terbaru per well (GET API)
  GET /api/wells/{id}/sensor/stream?after_id=N  -> semua log baru sejak cursor tersimpan
                            |
                            v
FastAPI + APScheduler :8001
  GET  /api/v1/simulator/sensors/latest  -> sensor terbaru tiap well, BUKAN prediksi
  GET  /api/v1/simulator/sensors/recent  -> beberapa sensor terbaru tiap well
  POST /api/v1/sync-all                 -> ambil logs + ONNX + simpan
  Scheduler setiap 60 detik            -> jalankan sync-all otomatis
                            |
                            v
SQLite AI predictions, cursor dan status scheduler
  GET /api/v1/predictions/latest -> prediksi terbaru tiap well
  GET /api/v1/predictions        -> history
  GET /api/v1/scheduler/status   -> heartbeat + hasil terakhir
```

- **Tidak butuh input field sensor** untuk sinkronisasi otomatis.
- Mode diambil dari `activity_type` tiap log Laravel (`drilling` atau `casing_trip`), **bukan disimpulkan dari nama well**.
- Model prediksi **batch per mode** dan **hanya untuk sensor baru** (`after_id`/cursor tersimpan). Unique `(well_id, sensor_log_id)` mencegah duplikasi.
- Cursors disimpan bersama hasil prediksi dalam satu transaksi database; saat gagal, page tersebut bisa dicoba lagi.
- API dan scheduler adalah **dua proses berbeda** supaya tidak menjalankan jadwal ganda saat Uvicorn menggunakan `--reload` atau multiple workers.
- Dua scheduler untuk satu database ditolak oleh file lock; sinkronisasi manual dan scheduler ke well yang sama juga diserialisasikan.

## Struktur utama

```text
app.py
ai_service/
  api.py                endpoint FastAPI dan auth
  config.py             pengaturan .env
  sensor_client.py      client HTTP Laravel wells, latest, stream
  inference.py          validasi feature, ONNX batch
  pipeline.py           sinkronisasi + per-well lock + fetch latest
  storage.py            SQLite prediction, cursor, scheduler heartbeat
  scheduler.py          APScheduler background worker setiap 60 detik
  worker.py             alias CLI lama ke scheduler.py
  smoke_test.py         test 2 model ONNX sungguhan
artifacts/                model drilling asli
artifacts-ct/             model casing asli
tests/                    pengujian API, client, scheduler, storage
postman-ai-simulator.json
requirements.txt
.env.example
compose.yaml
```

## Langkah 1 — Laravel sensor simulator (Git Bash Windows)

Terminal A (folder Laravel):

```bash
php artisan serve --host=127.0.0.1 --port=8000
```

Pastikan Laravel sudah `php artisan migrate`, well terbuat, dataset diimpor, dan API `/api/wells` dapat diakses. Untuk menghasilkan data baru, jalankan **terminal Laravel lain**:

```bash
php artisan sensor:simulate --mode=casing_trip --well=WELL-001 --interval=1
```

Jika hanya mempunyai dataset casing trip, jangan berharap prediksi drilling muncul sampai simulator menyediakan log `activity_type=drilling`.

## Langkah 2 — Install dan konfigurasi AI Service (Git Bash Windows)

```bash
py -3.11 -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

**Jika `.env` sudah ada, JANGAN timpa;** cukup tambahkan pengaturan baru.

Contoh `.env` minimal:

```dotenv
SENSOR_API_URL=http://127.0.0.1:8000/api
SENSOR_API_TOKEN=
AI_API_KEY=
AI_DATABASE_PATH=./data/predictions.sqlite3

# Kosong = otomatis ambil SEMUA well active Laravel (tidak perlu ID manual)
AI_WELL_IDS=
SCHEDULER_INTERVAL_SECONDS=60
SCHEDULER_RUN_ON_STARTUP=true
POLL_PAGE_LIMIT=100
POLL_MAX_PAGES=5
SYNC_LOCK_TIMEOUT_SECONDS=15
LATEST_FETCH_CONCURRENCY=5
```

Jika Laravel `.env` berisi `SENSOR_PUBLIC_READS=false`, login Laravel terlebih dahulu dan masukkan token Sanctum pada `SENSOR_API_TOKEN`. `AI_API_KEY` sebaiknya diisi secret panjang jika tidak sekadar testing lokal; akses endpoint API AI perlu header `X-API-Key` saat diaktifkan.

**Perhatian pengguna v2:** bersihkan `AI_WELL_IDS=1` menjadi `AI_WELL_IDS=` untuk semua well. Konfigurasi lama `POLL_INTERVAL_SECONDS=2` **tidak digunakan** scheduler v3; interval baru adalah `SCHEDULER_INTERVAL_SECONDS=60`.

Jalankan tes model ONNX asli:

```bash
python -m ai_service.smoke_test
```

## Langkah 3 — Jalankan API dan scheduler (dua terminal)

Terminal B — FastAPI (di folder AI):

```bash
source .venv/Scripts/activate
python -m uvicorn app:app --reload --host 127.0.0.1 --port 8001
```

Swagger: http://127.0.0.1:8001/docs

Terminal C — APScheduler (di folder AI yang sama):

```bash
source .venv/Scripts/activate
python -m ai_service.scheduler
```

- Default `SCHEDULER_RUN_ON_STARTUP=true`: **prediksi sekali langsung setelah scheduler start**, lalu berjalan **setiap 60 detik** sampai dihentikan dengan Ctrl+C.
- Tanpa startup sync: `python -m ai_service.scheduler --no-run-on-startup`.
- Satu kali sinkronisasi semua well lalu keluar: `python -m ai_service.scheduler --once`.
- `python -m ai_service.worker` masih didukung sebagai alias, **jangan jalankan keduanya sekaligus**.
- Jika jumlah log baru melebihi `POLL_PAGE_LIMIT × POLL_MAX_PAGES` per well, sisanya akan diproses pada jadwal berikutnya (cursor tidak hilang). Atur batas sesuai beban.

> **FastAPI saja tidak menjalankan APScheduler.** Jalankan terminal C, atau gunakan Docker Compose untuk menyalakan API dan scheduler bersama. Memasang job langsung di proses FastAPI saat `--reload`/multi-worker berisiko menjalankan job lebih dari sekali.

## Endpoint penting & uji Postman (API :8001)

| Method | URL | Akses data & efek |
|---|---|---|
| `GET` | `/health` | Status FastAPI & model |
| `GET` | `/api/v1/wells` | List well aktif Laravel, atau yang dikonfigurasi |
| `GET` | `/api/v1/simulator/sensors/latest` | **Fresh GET Laravel:** satu sensor terbaru tiap well, tanpa menyimpan prediksi |
| `GET` | `/api/v1/simulator/sensors/recent?per_well=10` | **Fresh GET Laravel:** 10 sensor terbaru setiap well, terkelompok per well |
| `POST` | `/api/v1/sync-all` | **Fetch stream semua well + jalankan ONNX + simpan**; tanpa body |
| `POST` | `/api/v1/wells/1/sync` | Satu well tertentu, alternatif |
| `GET` | `/api/v1/predictions/latest` | Satu prediksi terakhir per well dari SQLite |
| `GET` | `/api/v1/predictions?limit=10` | History prediksi yang sudah tersimpan |
| `GET` | `/api/v1/wells/1/predictions/latest` | History terakhir satu well |
| `GET` | `/api/v1/scheduler/status` | Heartbeat, interval, pekerjaan terakhir, errors, berikutnya |
| `GET` | `/api/v1/stats` | Total prediksi & well yang sudah sync |
| `GET` | `/api/v1/models` | Features dan label dua model ONNX |
| `POST` | `/api/v1/predict/activity` | Prediksi manual drilling (tidak disimpan) |
| `POST` | `/api/v1/predict/casing` | Prediksi manual casing (tidak disimpan) |

**Tes urut tanpa body:**

```http
GET http://127.0.0.1:8001/api/v1/wells
GET http://127.0.0.1:8001/api/v1/simulator/sensors/latest
GET http://127.0.0.1:8001/api/v1/simulator/sensors/recent?per_well=10
POST http://127.0.0.1:8001/api/v1/sync-all
GET http://127.0.0.1:8001/api/v1/predictions/latest
GET http://127.0.0.1:8001/api/v1/predictions?limit=10
GET http://127.0.0.1:8001/api/v1/scheduler/status
```

Contoh format respons sensor terbaru (angka contoh):

```json
{
  "total_wells": 2,
  "total_sensors": 1,
  "data": [{"id": 25, "well_id": 1, "activity_type": "casing_trip", "hookload": 110.0}],
  "errors": [{"well_id": 2, "error": "Laravel well or endpoint not found (HTTP 404)"}]
}
```

Contoh hasil `POST /api/v1/sync-all` (angka contoh):

```json
{
  "total_wells": 2,
  "results": [
    {"well_id": 1, "processed": 60, "new_predictions": 60, "unsupported_mode_skipped": 0, "next_cursor": 250, "has_more": false},
    {"well_id": 2, "processed": 0, "new_predictions": 0, "unsupported_mode_skipped": 0, "next_cursor": 0, "has_more": false}
  ],
  "errors": []
}
```

`new_predictions=0` normal ketika tidak ada data baru. Scheduler akan menemukan data baru saat simulator Laravel memproduksinya. GET `simulator/sensors/latest` dan `simulator/sensors/recent` **tidak** mengubah cursor/history.

**Status scheduler:** `active_recently` berarti heartbeat terdeteksi dalam ~45 detik; indikator ini bukan bukti absolut process masih hidup. `last_status` dapat berupa `running`, `success`, `partial_failure` atau `failed`. Jika worker tidak dijalankan, status awal `active_recently=false`.

## Migrasi dari v2

1. Hentikan FastAPI, worker v2, dan simulator sementara sebelum mengubah konfigurasi.
2. Extract project v3; siapkan `.env` dengan `SCHEDULER_INTERVAL_SECONDS=60` dan kosongkan `AI_WELL_IDS` untuk all wells.
3. `python -m pip install -r requirements.txt` (menambahkan APScheduler dan filelock).
4. Jika ingin **melanjutkan history dan cursor** dari v2, set `AI_DATABASE_PATH` menunjuk file SQLite v2 yang sama; schema scheduler baru dibuat otomatis tanpa menghapus history. Pastikan proses v2 sudah berhenti dan database tidak sedang dipindah saat ada transaksi.
5. Jika ingin history baru/terpisah untuk tes, gunakan file database lain seperti `./data/predictions-v3.sqlite3`.
6. Jalankan API, lalu satu scheduler.

> Jangan hapus database lama hanya karena history sudah berisi prediksi; jika file database diganti, cursor pun dimulai lagi dari 0 sehingga seluruh log historis dari Laravel dapat diprediksi ulang ke database baru.

## Pengujian

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ai_service.smoke_test
```

Unit/integration tests memakai fake ONNX predictor dan simulator tiruan. **Smoke test menggunakan dua ONNX asli**, perlu ONNX Runtime terpasang. Tes real endpoint Laravel juga perlu dicoba di komputer kamu; test tiruan tidak membuktikan seluruh environment lokal pengguna berjalan.

## Docker lokal (alternatif dua terminal)

Pastikan Docker Desktop aktif, konfigurasi `.env` sesuai host, dan Laravel dapat diakses dari Docker. `compose.yaml` menjalankan `ai-api` + **tepat satu** `ai-worker` scheduler:

```bash
docker compose up --build
```

Pada Windows Docker, `SENSOR_API_URL` untuk container diarahkan ke `http://host.docker.internal:8000/api`. Laravel harus mendengarkan di interface yang dapat dijangkau dari container (bukan hanya `127.0.0.1`). Ini hanya untuk development, bukan deployment production.

## Batasan & troubleshooting

- Port **8000** = Laravel; port **8001** = FastAPI. AI mengambil sensor Laravel (tidak butuh hosting untuk keduanya jika lokal).
- `404` saat fetch latest sebuah well biasanya berarti well tidak punya sensor; respons berisi `errors` tanpa menghentikan well lain.
- `422` endpoint prediksi manual: ada feature model wajib yang belum tersedia; gunakan auto-sync supaya data langsung dari Laravel. Auto-sync tetap membutuhkan fitur numerik yang valid dari sumber.
- `502` dari AI: Laravel tidak reachable, token salah, atau format response berbeda dari backend enhanced.
- `409` pada sync satu well: sedang ada sync lain ke well tersebut, coba lagi.
- Scheduler berjalan tapi `new_predictions=0`: periksa Laravel simulator masih menghasilkan sensor baru dan nilai `AI_WELL_IDS`.
- `active_recently=false`: scheduler terminal belum berjalan, berhenti, atau heartbeat tidak dapat menulis SQLite.
- Model tidak divalidasi dengan runtime nyata di environment packaging; **jalankan smoke_test sebelum demo**.
- SQLite cukup untuk dev lokal satu scheduler dan API; untuk production volume besar gunakan PostgreSQL, queue, observability, dan API auth berlapis.
