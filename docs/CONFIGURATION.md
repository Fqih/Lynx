# Configuration

All settings come from environment variables. Copy `.env.example` to `.env`.

| Variable | Required | Description |
|---|---|---|
| `SECRET_KEY` | yes | JWT signing key. No default on purpose. Generate with `openssl rand -hex 32`. |
| `COOKIE_SECURE` | no | `true` by default. Set `false` only for local HTTP development. |
| `DEMO_USERNAME`, `DEMO_PASSWORD` | yes | Credentials for the demo user (redirects to `/demo`). Change the example values. |
| `DASHBOARD_USERNAME`, `DASHBOARD_PASSWORD` | yes | Credentials for the dashboard user. Change the example values. |
| `DEEPSEEK_API_KEY` | yes | API key for the agentic explanation pipeline. |
| `DEEPSEEK_AGENT_MODEL` | no | Model for analyst agents (default `deepseek-chat`). |
| `DEEPSEEK_SYNTH_MODEL` | no | Model for the synthesis step (default `deepseek-reasoner`). |
| `POSTGRES_HOST`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`, `POSTGRES_PORT` | yes | PostgreSQL connection. |
| `MEMGRAPH_URI`, `MEMGRAPH_USER`, `MEMGRAPH_PASSWORD` | yes | Memgraph connection (Bolt). |
| `CORS_ORIGIN_1`, `CORS_ORIGIN_2` | no | Allowed browser origins. |
| `PROMETHEUS_AUTH` | compose only | Password for the Prometheus endpoint behind Caddy. |
| `PROMETHEUS_URL` | no | Prometheus query URL used by the monitoring page. |
| `LIVE_GRAPH_WINDOW` | no | Max live nodes kept in the in-memory graph (default 5000). |

The fraud decision threshold lives in `config/thresholds.json`.
