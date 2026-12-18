# Prometheus Setup untuk Lynx Fraud Detection

## Apa yang dilakukan

Prometheus scrape metrics dari Lynx API di `localhost:8000/metrics` setiap 10 detik.
Metrics yang dikumpulkan:

| Metric | Deskripsi |
|---|---|
| `model_inference_duration_seconds` | Latensi GAT inference |
| `llm_explanation_duration_seconds` | Latensi LLM explanation |
| `fraud_predictions_total` | Counter fraud predictions |
| `review_actions_total` | Counter review actions |

## Cara Pasang di Azure VM

### 1. SSH ke Azure VM

```bash
ssh username@your-azure-vm-ip
```

### 2. Install Prometheus

```bash
# Download Prometheus (ganti versi sesuai OS)
wget https://github.com/prometheus/prometheus/releases/download/v2.51.0/prometheus-2.51.0.linux-amd64.tar.gz
tar xvf prometheus-2.51.0.linux-amd64.tar.gz
sudo mv prometheus-2.51.0.linux-amd64 /opt/prometheus
```

### 3. Salin config ke VM

Salin folder `prometheus/` ke VM, atau buat file langsung di VM:

```bash
sudo nano /opt/prometheus/prometheus.yml
# paste isi prometheus.yml
```

### 4. Verify config

```bash
/opt/prometheus/promtool check config /opt/prometheus/prometheus.yml
```

### 5. Jalankan Prometheus

```bash
# Run langsung (test dulu)
sudo /opt/prometheus/prometheus --config.file=/opt/prometheus/prometheus.yml --storage.tsdb.path=/opt/prometheus/data

# Atau buat systemd service
sudo nano /etc/systemd/system/prometheus.service
```

### 6. Systemd Service

```ini
[Unit]
Description=Prometheus Monitoring
After=network.target

[Service]
User=prometheus
ExecStart=/opt/prometheus/prometheus --config.file=/opt/prometheus/prometheus.yml --storage.tsdb.path=/opt/prometheus/data
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable prometheus
sudo systemctl start prometheus
```

### 7. Verifikasi

- Buka `http://your-vm-ip:9090` di browser
- Buka Graph → ketik `model_inference_duration_seconds` → Execute
- Cek Status → Targets — pastikan `lynx-api` status `UP`

## Opsional: Node Exporter (untuk CPU/memory host)

```bash
wget https://github.com/prometheus/node_exporter/releases/download/v1.7.0/node_exporter-1.7.0.linux-amd64.tar.gz
tar xvf node_exporter-1.7.0.linux-amd64.tar.gz
sudo mv node_exporter-1.7.0.linux-amd64 /opt/node_exporter

# Systemd
sudo nano /etc/systemd/system/node_exporter.service
```

Systemd node_exporter:
```ini
[Unit]
Description=Node Exporter
After=network.target

[Service]
ExecStart=/opt/node_exporter/node_exporter
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable node_exporter
sudo systemctl start node_exporter
```

## Troubleshooting

### Prometheus tidak bisa scrape Lynx API
- Pastikan port 8000 terbuka di Azure NSG/Firewall
- Pastikan Lynx API accessible dari VM: `curl http://localhost:8000/metrics`

### Metrics tidak muncul
- Cek Targets: `http://vm-ip:9090/targets`
- Lynx API harus jalan di port 8000

### Latency monitoring tetap kosong
- Pastikan `prometheus_url` di monitoring endpoint mengarah ke IP VM Prometheus
- Cek apakah Prometheus reachable dari Lynx API