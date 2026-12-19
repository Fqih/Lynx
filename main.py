"""main.py — FastAPI entry point for Lynx."""

import os
import random
import numpy as np
import torch
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, RedirectResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator

from core.model.model import load_model, load_graph
from core.rate_limit import (
    limiter,
    rate_limit_exceeded_handler,
    _SLOWAPI_AVAILABLE,
)
from services import db_service
from api.routes import auth, transactions, stats, monitoring, generate, model, audit, admin, reports

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Reproducibility seed ─────────────────────────────────────────────────────
# Default 42 (matches notebook training). Override via SEED env var for eval
# runs that want a different deterministic behavior. Affects random eviction
# ties, numpy ops in preprocessing, and torch dropout (in train mode).
SEED = int(os.getenv("SEED", "42"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    import asyncio

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    print(f"[Lynx] Seed set to {SEED}")
    print("[Lynx] Loading GAT model...")
    load_model()
    print("[Lynx] Loading static graph...")
    load_graph()

    # Synchronously add columns that endpoints query at request-time.
    # Without this, if the user hits /api/monitoring/dashboard BEFORE the
    # background bootstrap completes, the SELECT on inference_duration_ms
    # raises `column does not exist` (500). ALTER TABLE ADD COLUMN IF NOT
    # EXISTS is fast (~0.05s warm) so the boot cost is negligible.
    try:
        from services.migrate import run_migrations

        applied = run_migrations()
        if applied:
            print(f"[Lynx] Applied migrations: {', '.join(applied)}")
    except Exception as e:
        print(f"[Lynx][Warning] migrations failed: {e}")

    try:
        db_service.ensure_critical_columns()
    except Exception as e:
        print(f"[Lynx][Warning] ensure_critical_columns failed: {e}")

    print("[Lynx] Schema bootstrap running in background (does NOT block boot)...")

    # ensure_indexes() runs 9 CREATE INDEX statements serially; on a 5M+
    # row `log_current` and 10M-row `transactions` the first cold run
    # takes several minutes (especially over a remote DB like Azure PG).
    # Running it inline would freeze the HTTP server boot. Offload it to
    # a background task — the app accepts requests immediately and the
    # schemas land whenever they're ready. If a query hits the server
    # BEFORE the indexes exist, Postgres just does the slower
    # non-indexed plan for that one request — it doesn't error.
    async def _schema_bootstrap_background():
        # Each step MUST be independent — failing one (e.g. CREATE INDEX
        # on a column that doesn't exist on the live DB) should NOT skip
        # the rest (e.g. ensure_reports_schema which creates the `reports`
        # table the SAR pipeline depends on).
        for step_name, step_fn in (
            ("ensure_indexes", db_service.ensure_indexes),
            ("ensure_ai_request_logs_schema", db_service.ensure_ai_request_logs_schema),
            ("ensure_reports_schema", db_service.ensure_reports_schema),
        ):
            try:
                await asyncio.to_thread(step_fn)
            except Exception as e:  # noqa: BLE001
                print(f"[Lynx][Warning] Schema bootstrap step {step_name!r} failed: {e}")

    if os.getenv("LYNX_DISABLE_BACKGROUND_INIT") != "1":
        asyncio.create_task(_schema_bootstrap_background())

    # Kick off ALL Memgraph initialization (driver connect + index DDL +
    # backfill from Postgres) in a background task. None of this should
    # block the HTTP server coming up — the dashboard falls back to
    # Postgres `transactions` if Memgraph is empty, so the user always sees
    # data even when the graph is still warming up.
    async def _memgraph_init_background():
        try:
            from services import db_service
            from services import memgraph_service

            # First connect triggers CREATE INDEX (User.userId, Merchant.name,
            # :TRANSACTION). Fast on a cold graph; can hang on a 10M node
            # graph if WAL is corrupt — but that's fine, server is already up.
            print("[Lynx] Memgraph background init: warming driver...")
            try:
                await asyncio.wait_for(
                    asyncio.to_thread(memgraph_service._get_driver),
                    timeout=30.0,
                )
            except asyncio.TimeoutError:
                print(
                    "[Lynx][Warning] Memgraph driver warm-up exceeded 30s, "
                    "skipping — server will fall back to Postgres"
                )
                return
            # Decide which way the sync should go:
            #   - Memgraph empty + log_current has rows → backfill Memgraph
            #     from log_current (the historical restore path).
            #   - Memgraph has rows + log_current empty → rebuild log_current
            #     from Memgraph (the wipe-recovery path; user picked
            #     "Memgraph is source of truth" in design).
            #   - Both populated → noop (live submission path covers both).
            try:
                mg_count_res = await asyncio.to_thread(
                    memgraph_service._run_query, "MATCH (n) RETURN count(n) AS c"
                )
                mg_count = int(mg_count_res[0]["c"]) if mg_count_res else 0
            except Exception:
                mg_count = 0

            lc_count = await asyncio.to_thread(db_service.count_log_current)
            print(f"[Lynx] sync gate: memgraph={mg_count} nodes, log_current={lc_count} rows")

            if mg_count == 0 and lc_count > 0:
                print("[Lynx] Memgraph empty, backfilling from Postgres log_current...")
                n = await asyncio.to_thread(memgraph_service.populate_from_postgres_if_empty)
                if n:
                    print(f"[Lynx] Memgraph backfilled: {n} rows")
            elif mg_count > 0 and lc_count == 0:
                print("[Lynx] log_current empty, rebuilding from Memgraph...")
                n = await asyncio.to_thread(memgraph_service.rebuild_log_current_from_memgraph)
                if n:
                    print(f"[Lynx] log_current rebuilt: {n} rows")
            else:
                print(
                    f"[Lynx] both populated, skipping sync (memgraph={mg_count},"
                    f" log_current={lc_count})"
                )
        except Exception as e:
            print(f"[Lynx][Warning] Memgraph background init failed: {e}")

    if os.getenv("LYNX_DISABLE_BACKGROUND_INIT") != "1":
        asyncio.create_task(_memgraph_init_background())
    print("[Lynx] Ready.")
    yield
    from services.memgraph_service import close_driver

    close_driver()


app = FastAPI(
    title="Lynx API",
    description="GAT-based fraud detection with Memgraph + DeepSeek Agentic XAI",
    version="2.0.0",
    lifespan=lifespan,
)

# ── Rate limiter wiring ───────────────────────────────────────────────────────
app.state.limiter = limiter
if _SLOWAPI_AVAILABLE:
    app.add_exception_handler(429, rate_limit_exceeded_handler)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        os.getenv("CORS_ORIGIN_1", "https://lynx.example.com"),
        os.getenv("CORS_ORIGIN_2", "http://localhost"),
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Requested-With", "X-API-Key"],
    expose_headers=["X-RateLimit-Limit", "X-RateLimit-Remaining", "X-RateLimit-Reset"],
)

# ── Prometheus instrumentation ────────────────────────────────────────────────
Instrumentator().instrument(app).expose(app)


# ── Global exception handlers ─────────────────────────────────────────────────
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "detail": f"Validation error: {exc.errors()[0]['msg'] if exc.errors() else str(exc)}"
        },
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    # Log full traceback server-side; return clean JSON to client.
    import traceback

    traceback.print_exc()
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


# ── Static files ──────────────────────────────────────────────────────────────
static_dir = os.path.join(BASE_DIR, "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")


# ── Page routes ───────────────────────────────────────────────────────────────


@app.get("/")
def serve_login():
    return FileResponse(os.path.join(static_dir, "login.html"))


@app.get("/health")
def health_check():
    return {"status": "up", "database": "connected"}


def _check_token(request: Request) -> bool:
    """Synchronous token check used by the HTML page routes."""
    from api.routes.auth import COOKIE_NAME, SECRET_KEY, ALGORITHM
    from jose import jwt, JWTError

    token = request.cookies.get(COOKIE_NAME)
    if not token:
        return False
    try:
        jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return True
    except JWTError:
        return False


@app.get("/demo")
def serve_demo(request: Request):
    if not _check_token(request):
        return RedirectResponse("/")
    return FileResponse(os.path.join(static_dir, "demo.html"))


@app.get("/dashboard")
def serve_dashboard(request: Request):
    if not _check_token(request):
        return RedirectResponse("/")
    return FileResponse(os.path.join(static_dir, "dashboard.html"))


@app.get("/monitoring")
def serve_monitoring(request: Request):
    if not _check_token(request):
        return RedirectResponse("/")
    return FileResponse(os.path.join(static_dir, "monitoring.html"))


@app.get("/audit")
def serve_audit(request: Request):
    if not _check_token(request):
        return RedirectResponse("/")
    return FileResponse(os.path.join(static_dir, "audit.html"))


@app.get("/transactions/{log_id}")
def serve_transaction_detail(request: Request, log_id: int):
    """Transaction detail page — URL is /transactions/{log_id} as built by
    audit.html row links. The page reads log_id from window.location.pathname."""
    if not _check_token(request):
        return RedirectResponse("/")
    return FileResponse(os.path.join(static_dir, "transaction.html"))


@app.get("/transaction/{log_id}")
def serve_transaction_detail_alt(request: Request, log_id: int):
    """Alias /transaction/{log_id} (singular) — same page, in case anyone
    navigates without the trailing 's'."""
    if not _check_token(request):
        return RedirectResponse("/")
    return FileResponse(os.path.join(static_dir, "transaction.html"))


# ── API routers ───────────────────────────────────────────────────────────────

app.include_router(auth.router, prefix="/api")
app.include_router(transactions.router, prefix="/api")
app.include_router(stats.router, prefix="/api")
app.include_router(monitoring.router, prefix="/api")
app.include_router(generate.router, prefix="/api")
app.include_router(model.router, prefix="/api")
app.include_router(audit.router, prefix="/api")
app.include_router(admin.router, prefix="/api")
app.include_router(reports.router, prefix="/api")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
