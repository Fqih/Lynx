# Lynx (Bahasa Indonesia)

Lynx menilai risiko fraud transaksi kartu kredit dengan Graph Attention Network
(GAT) dan menjelaskan tiap keputusan lewat pipeline LLM agentik. Berbentuk layanan
FastAPI dengan dashboard web. Dokumentasi lengkap (Inggris) ada di [README.md](README.md).

Lynx berawal dari proyek skripsi. Ini perangkat lunak riset, bukan sistem fraud
siap produksi. Baca bagian Keterbatasan di README utama.

## Coba cepat (Docker)

```bash
git clone https://github.com/Fqih/Lynx.git && cd Lynx
python3 -m scripts.download_models
docker compose -f docker-compose.dev.yml up --build
docker compose -f docker-compose.dev.yml exec lynx-api python -m scripts.seed_demo
```

Buka <http://127.0.0.1:8000>, login `demo` / `demo-pass`. Penjelasan LLM berupa
placeholder (`LLM_MODE=mock`); set `LLM_MODE=live` dan `LLM_API_KEY` untuk yang asli.

## Dipasang ke sistem Anda tanpa mengubah produksi

- Lynx memakai skema PostgreSQL sendiri (`LYNX_DB_SCHEMA`, default `lynx`). Tabel Anda
  tidak disentuh.
- Kirim transaksi langsung lewat API dengan header `X-API-Key`, dan/atau impor riwayat
  berlabel lewat file pemetaan kolom `config/source.yaml` (akses baca saja).
- Cek kecocokan model pada data Anda: `python -m scripts.evaluate`.

Panduan lengkap: [docs/INTEGRATION.md](docs/INTEGRATION.md).

## Lisensi

[MIT](LICENSE)
