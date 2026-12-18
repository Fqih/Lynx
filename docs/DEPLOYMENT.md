# Deployment

The reference setup is Docker Compose v2 (`docker compose`, with a space) on a
single Linux host: Lynx API, Caddy (TLS), and Prometheus. Memgraph and
PostgreSQL run separately.

## 1. Prepare the host

```bash
git clone https://github.com/Fqih/Lynx.git && cd Lynx
cp .env.example .env     # fill in real values, see docs/CONFIGURATION.md
```

Edit `Caddyfile` and replace `lynx.example.com`, `prometheus.lynx.example.com`,
and the ACME email with your own domain and address.

## 2. Memgraph

Memgraph is not part of the compose file so its data survives redeploys:

```bash
docker run -d --name lynx-memgraph --restart unless-stopped \
  -p 127.0.0.1:7687:7687 \
  -e MEMGRAPH_USER=<user> -e MEMGRAPH_PASSWORD=<password> \
  -v lynx-mgdata:/var/lib/memgraph \
  memgraph/memgraph-platform:latest
```

Attach it to the compose network (or set `MEMGRAPH_URI` to a reachable address).
Populate it from PostgreSQL with `scripts/populate_memgraph.py`
(needs `MEMGRAPH_USER` and `MEMGRAPH_PASSWORD` in the environment).

## 3. Start

```bash
docker compose up -d --build
docker compose ps
docker compose logs -f lynx-api
```

Update only the API without touching other services:

```bash
docker compose up -d --build --no-deps lynx-api
```

If a stale container blocks the update:

```bash
docker ps -a -q --filter name=lynx-api | xargs -r docker rm -f
docker compose up -d --no-deps --force-recreate lynx-api
```

## Hardening checklist

- Use strong, unique values for `SECRET_KEY` and all passwords.
- Keep `COOKIE_SECURE=true` behind HTTPS.
- Do not expose PostgreSQL or Memgraph to the public internet.
- Restrict Prometheus (port 9090) to localhost or the reverse proxy.
