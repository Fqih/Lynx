# ── STAGE 1: BUILD STAGE (Untuk instalasi dan kompilasi dependensi) ───────────
FROM python:3.12-slim AS builder

WORKDIR /app

# Install dependensi sistem yang dibutuhkan untuk kompilasi library (seperti torch-geometric)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements.txt lebih awal agar pip bisa membaca semua dependensi sekaligus
COPY requirements.txt .

# STEP 1: Kunci instalasi PyTorch CPU-only murni dengan timeout aman agar tidak terputus
RUN pip install --no-cache-dir \
    --default-timeout=1000 \
    --prefix=/install \
    torch==2.5.1 \
    --index-url https://download.pytorch.org/whl/cpu

# STEP 2: Install sisa dependensi lainnya dari requirements.txt ke direktori /install
# Ditambahkan --extra-index-url agar torch-geometric dll tidak menarik ulang PyTorch versi GPU
RUN pip install --no-cache-dir \
    --default-timeout=1000 \
    --prefix=/install \
    -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu


# ── STAGE 2: PRODUCTION STAGE (Image akhir yang akan di-push ke Docker Hub) ──
FROM python:3.12-slim

LABEL maintainer="Lynx Fraud Detection"

# Mengatur environment agar Python berjalan optimal di dalam container
ENV PYTHONUNBUFFERED=1 \
    PYTHONTONTWRITEBYTECODE=1 \
    PORT=8000

WORKDIR /app

# Install runtime dependencies yang dibutuhkan saat aplikasi berjalan
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libpq5 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/bash appuser

# Copy seluruh hasil instalasi Python packages (termasuk torch & deps lainnya) dari stage builder
COPY --from=builder /install /usr/local

# Copy seluruh kode aplikasi lokal ke dalam container
COPY --chown=appuser:appuser . .

# Menggunakan user non-root demi keamanan kontainer skripsi Anda
USER appuser

# Membuka port 8000 ke jaringan internal docker
EXPOSE 8000

# Health check: Mengetuk endpoint '/health' sesuai dengan yang ada di main.py setiap 30 detik
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"

# Perintah utama untuk menjalankan FastAPI API Lynx
CMD ["python", "main.py"]