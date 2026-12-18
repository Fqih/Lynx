# scripts/restore_fraud_history.py — Restore ≥10M fraud rows to `log_current`

## Apa yang dilakukan

Script ini me-restore **baris fraud historis** dari tabel `transactions` (sumber IBM Kaggle / dataset historis Anda) ke `log_current` (tabel yang dibaca dashboard). Setelah selesai, dashboard langsung punya data graf dan histori fraud yang kaya.

## Cara pakai

### 1. Smoke-test kecil dulu (rekomendasi)

```bash
ssh user@your-server
docker cp scripts/restore_fraud_history.py lynx-api:/tmp/
docker exec lynx-api python /tmp/restore_fraud_history.py --fraud 1000 --non-fraud 1000
```

Verifikasi:
```bash
docker exec lynx-api psql -U postgres -d lynx -c "SELECT COUNT(*), prediction_label FROM log_current GROUP BY prediction_label"
```

### 2. Restore penuh (10 juta fraud + 10 juta non-fraud)

```bash
docker exec lynx-api python /tmp/restore_fraud_history.py --fraud 10000000 --non-fraud 10000000
```

Estimasi: ~30-50 menit untuk 20M rows (Postgres Azure normal).

### 3. Restore sesuai logika notebook (RECOMMENDED untuk skripsi)

Mengikuti logika cell-12 di `notebook/[SKRIPSI]Insert_Data_&_Setup(fix).ipynb`:
- Ambil **SEMUA fraud** dari `transactions` (~140k sesuai IBM Kaggle)
- Tambahkan sample **non-fraud** sampai total 10M
- Hasil: distribusi kelas realistic seperti dataset asli (~1.4% fraud)

```bash
docker exec lynx-api python /tmp/restore_fraud_history.py --notebook-style --total-target 10000000
```

Cocok untuk dipakai di thesis defense / demo karena data distribution match dengan notebook training.

### 4. Mulai dari bersih + re-populate Memgraph

```bash
# Wipe log_current, restore (notebook-style), lalu backfill Memgraph
docker exec lynx-api python /tmp/restore_fraud_history.py \
  --wipe \
  --notebook-style \
  --total-target 10000000 \
  --with-memgraph
```

⚠️ `--with-memgraph` akan populate Memgraph dengan **10M node + 10M edge** — bisa **30-60 menit** dan butuh RAM besar di container Memgraph. Tanpa flag ini, dashboard akan fallback ke Postgres untuk graf.

## Flags

| Flag | Default | Arti |
|---|---|---|
| `--fraud` | 10,000,000 | Jumlah baris fraud untuk restore (explicit mode) |
| `--non-fraud` | 10,000,000 | Jumlah baris non-fraud untuk restore (explicit mode) |
| `--notebook-style` | false | Pakai logika notebook: ambil SEMUA fraud + sample non-fraud |
| `--total-target` | 10,000,000 | Target total row untuk `--notebook-style` |
| `--wipe` | false | TRUNCATE log_current sebelum restore |
| `--with-memgraph` | false | Juga re-populate Memgraph dari log_current |
| `--batch-size` | 5000 | Rows per INSERT batch |

## Kolom yang dibaca dari `transactions`

Script auto-detect nama kolom. Support:
- Normalized: `user_id`, `merchant_name`, `amount`, `hour`, `is_fraud`, `mcc`, `zip`, `is_online`, `use_chip`, `has_error`
- IBM Kaggle raw: `User`, `Merchant Name`, `Amount`, `Time`, `Is Fraud?`, `MCC`, `Use Chip`, `Errors?`, plus `Year`/`Month`/`Day`

## Apa yang terjadi di `log_current` setelah restore

- `prediction_label = 'FRAUD'` untuk baris fraud → dashboard anggap "confirmed fraud history"
- `prediction_label = NULL` untuk non-fraud (akan di-analyze model kalau dibuka detail)
- `review_status = 'pending'` agar bisa di-review dari Audit page
- `merchant_fraud_rate` di-recalculate otomatis pakai aggregate `WHERE prediction_label = 'FRAUD'`

## Durasi & beban

- **10M fraud + 10M non-fraud**: ~30-50 menit (Azure Postgres standard tier)
- **CPU usage**: tinggi selama insert; bisa sedikit mengganggu transaksi demo live
- **Disk usage**: ~2-3 GB tambahan untuk 20M rows di Azure Postgres

## Monitoring selama restore

```bash
# Pantau progress
ssh user@your-server
watch -n 30 'docker exec lynx-api psql -U postgres -d lynx -c "SELECT COUNT(*) FROM log_current"'
```

Atau lihat log script langsung di terminal yang menjalankan `docker exec`.

## Cancel & cleanup

`Ctrl+C` aman — script rollback batch terakhir dan exit. Untuk hapus semua hasil:

```bash
docker exec lynx-api psql -U postgres -d lynx -c "TRUNCATE log_current RESTART IDENTITY"
```
