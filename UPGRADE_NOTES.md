# Apa yang ditambahkan pada v3?

1. Endpoint `GET /api/v1/simulator/sensors/latest`: fresh HTTP GET dari API Laravel ke semua well aktif (tanpa input record atau well ID; tanpa side effect).
2. Endpoint `POST /api/v1/sync-all` dipertahankan: sudah otomatis memilih semua well aktif (`AI_WELL_IDS` kosong), mengambil log baru via stream, prediksi batch ONNX lalu simpan hasil.
3. Endpoint `GET /api/v1/predictions/latest`: latest prediction satu per well (SQLite).
4. Endpoint `GET /api/v1/scheduler/status`: status heartbeat dan hasil sync terakhir (SQLite).
5. Dedicated `ai_service/scheduler.py` dengan `AsyncIOScheduler` dan `IntervalTrigger`, default **60 detik**, startup sync opsional, max instances 1, coalescing.
6. File locking lintas proses untuk mencegah dua scheduler berjalan untuk SQLite yang sama serta dua sync simultan pada well sama; cursor dan prediction tetap atomic/idempotent.
7. `ai_service/worker.py` tetap ada sebagai alias kompatibilitas ke APScheduler, bukan polling loop lama.
8. README Git Bash, Docker Compose, Postman Collection, serta unit/integration tests ditambah.

**Data history sebelumnya berasal dari `POST /sync-all`, `/wells/{id}/sync`, atau worker, bukan dari manual `POST /predict/activity|casing`.** History SQLite akan bertahan saat FastAPI restart. `GET /predictions` tidak melakukan inferensi dan tidak mem-fetch Laravel.

**PENTING:** scheduler berjalan sebagai proses terpisah `python -m ai_service.scheduler`; jalankan bersama FastAPI. Tidak disisipkan ke startup Uvicorn untuk menghindari job ganda ketika `--reload`/multiworker.

**Validasi:** semua 18 unit/integration tests lulus memakai fake ONNX+Laravel; satu test scheduler menggunakan paket APScheduler Python 3.11.2 yang ada pada venv source original di lingkungan verifikasi. Model ONNX nyata dan request ke Laravel milikmu belum bisa diuji dari lingkungan ini.

Tambahan: `GET /api/v1/simulator/sensors/recent?per_well=10` mengembalikan beberapa log sensor terbaru per well langsung dari Laravel, tanpa mengubah cursor/history.
