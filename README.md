# Proyek Submission SMSML_Raniah-Maritza

Deskripsi:

- Proyek ini berisi eksperimen dan artefak model machine learning untuk kasus persetujuan pinjaman (loan approval) dan alat monitoring/serving terkait.

Struktur penting:

- `Eksperimen_SML_Raniah-Maritza.txt/`: link repository untuk Eksperimen Dataset Pelatihan yang terdiri dari notebook eksperimen, serta automation preprocessing.
- `Membangun_model/` : skrip preprocessing, pemodelan, tuning, serta artefak MLflow (`mlruns/`, `mlartifacts/`).
- `Workflow-CI.txt/`: skrip workflow-CI mencakup proses training otomatis saat trigger berjalan, penyimpanan artefak ke repositori, serta proses pembuatan dan publikasi Docker Image ke Docker Hub.
- `Monitoring dan Logging/` : skrip dan konfigurasi untuk monitoring, Prometheus exporter, dan contoh bukti (Grafana/Prometheus).

Cara singkat menjalankan:

- Instal dependensi: `pip install -r Membangun_model/requirements.txt`.
- Jalankan eksperimen: `python Membangun_model/modelling.py` atau `python Membangun_model/modelling_tuning.py`.
- Untuk monitoring, periksa `Monitoring dan Logging/` untuk instruksi dan konfigurasi Prometheus/Grafana.

Catatan:

- Detail parameter eksperimen dan artefak disimpan dalam folder `Membangun_model/mlruns` dan `Membangun_model/mlartifacts` (MLflow).
