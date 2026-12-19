# API reference

Generated from the FastAPI app by `python -m scripts.export_openapi`.
The full machine-readable spec is [openapi.json](openapi.json); a running
server also serves interactive docs at `/docs`.

Browser clients authenticate with the cookie from `POST /api/auth/login`.
Machine clients can send `X-API-Key` (see `LYNX_API_KEYS`) on transaction endpoints.

## admin

| Method | Path | Summary |
|---|---|---|
| GET | `/api/admin/memgraph-index-check` | Memgraph Index Check |
| POST | `/api/admin/sync-from-memgraph` | Sync From Memgraph |
| GET | `/api/admin/sync-status` | Sync Status |
| POST | `/api/admin/sync-to-memgraph` | Sync To Memgraph |
| GET | `/api/admin/trace-cache` | Trace Cache Info |
| POST | `/api/admin/trace-cache/clear` | Trace Cache Clear |
| POST | `/api/admin/wipe-log-current` | Wipe Log Current |

## audit

| Method | Path | Summary |
|---|---|---|
| GET | `/api/audit/export.csv` | Export Csv |
| GET | `/api/audit/reviewers` | Get Reviewers |
| GET | `/api/audit/transactions` | Get Transactions |

## auth

| Method | Path | Summary |
|---|---|---|
| POST | `/api/auth/login` | Login |
| POST | `/api/auth/logout` | Logout |
| GET | `/api/auth/me` | Me |

## generate

| Method | Path | Summary |
|---|---|---|
| POST | `/api/generate/sample` | Generate Sample |

## model

| Method | Path | Summary |
|---|---|---|
| GET | `/api/model/status` | Get Model Status |

## monitoring

| Method | Path | Summary |
|---|---|---|
| GET | `/api/monitoring/dashboard` | Get Monitoring Dashboard Data |
| GET | `/api/monitoring/metrics` | Get Prometheus Raw Metrics |

## other

| Method | Path | Summary |
|---|---|---|
| GET | `/` | Serve Login |
| GET | `/audit` | Serve Audit |
| GET | `/dashboard` | Serve Dashboard |
| GET | `/demo` | Serve Demo |
| GET | `/health` | Health Check |
| GET | `/metrics` | Metrics |
| GET | `/monitoring` | Serve Monitoring |
| GET | `/transaction/{log_id}` | Serve Transaction Detail Alt |
| GET | `/transactions/{log_id}` | Serve Transaction Detail |

## reports

| Method | Path | Summary |
|---|---|---|
| GET | `/api/reports/{log_id}` | Fetch Sar Endpoint |
| POST | `/api/reports/{log_id}` | Generate Sar Endpoint |
| GET | `/api/reports/{log_id}/pdf` | Export Sar Pdf Endpoint |

## stats

| Method | Path | Summary |
|---|---|---|
| GET | `/api/stats/fraud-graph` | Get Fraud Graph |
| GET | `/api/stats/graph/filter` | Get Graph Filter |
| GET | `/api/stats/graph/track/{user_id}` | Get Graph Track User |
| GET | `/api/stats/merchant-summary` | Get Top Merchants Summary |
| GET | `/api/stats/merchant/fraud-sources` | Get Merchant Fraud Sources |
| GET | `/api/stats/merchants-list` | Get Merchants List |
| GET | `/api/stats/node-detail/{node_id}` | Get Node Detail |
| GET | `/api/stats/overview` | Get Overview |
| GET | `/api/stats/search/merchants` | Search Merchants |
| GET | `/api/stats/search/users` | Search Users |
| POST | `/api/stats/sync-fraud-edges` | Sync Fraud Edges |
| GET | `/api/stats/user-summary` | Get Top Users Summary |
| GET | `/api/stats/users-list` | Get Users List |

## transactions

| Method | Path | Summary |
|---|---|---|
| GET | `/api/transactions/all` | Get All |
| POST | `/api/transactions/submit` | Submit Transaction |
| GET | `/api/transactions/unread` | Get Unread |
| GET | `/api/transactions/{log_id}` | Get Transaction |
| POST | `/api/transactions/{log_id}/analyze` | Analyze Transaction |
| PATCH | `/api/transactions/{log_id}/review` | Review Transaction |
