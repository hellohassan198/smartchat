import os
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware
from database import Base, engine
from routers import auth, chatbots, payment, admin
from pinecone_ingest import router as pinecone_router
from crawlee_ingest import router as crawlee_router
from crawlee_scrape import router as scrape_router


app = FastAPI(title="SmartChat API", version="2.0.0")


@app.on_event("startup")
def _create_tables():
    try:
        Base.metadata.create_all(bind=engine)
        print("DB tables ready")
    except Exception as exc:
        print("WARNING: create_all failed:", exc)


# ── CORS (always attach headers, even on 500) ───────────────
_default_origins = [
    "http://localhost:5173",
    "http://localhost:3000",
    "http://127.0.0.1:5173",
    "http://localhost:8080",
    "http://127.0.0.1:8080",
    "http://localhost",
    "http://127.0.0.1",
    "null",
    "https://smartchat-mu.vercel.app",
]
_extra = [o.strip().rstrip("/") for o in os.getenv("FRONTEND_ORIGINS", "").split(",") if o.strip()]
_ALLOWED = set(_default_origins + _extra)


def _cors_headers(origin: str | None) -> dict:
    # Reflect allowed / vercel origins so browser never hides real API errors
    if not origin:
        return {}
    ok = (
        origin in _ALLOWED
        or origin.endswith(".vercel.app")
        or origin.startswith("http://localhost")
        or origin.startswith("http://127.0.0.1")
    )
    if not ok:
        return {}
    return {
        "Access-Control-Allow-Origin": origin,
        "Access-Control-Allow-Credentials": "true",
        "Access-Control-Allow-Methods": "GET, POST, PUT, PATCH, DELETE, OPTIONS, HEAD",
        "Access-Control-Allow-Headers": "*",
        "Access-Control-Max-Age": "600",
        "Vary": "Origin",
    }


class EnsureCORSMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        origin = request.headers.get("origin")
        if request.method == "OPTIONS":
            return Response(status_code=200, headers=_cors_headers(origin))
        try:
            response = await call_next(request)
        except Exception as exc:
            print("UNHANDLED:", exc)
            response = JSONResponse({"detail": str(exc)}, status_code=500)
        for k, v in _cors_headers(origin).items():
            response.headers[k] = v
        return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=list(_ALLOWED),
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Last added = outermost — guarantees CORS headers even on crashes
app.add_middleware(EnsureCORSMiddleware)


@app.exception_handler(Exception)
async def _unhandled(request: Request, exc: Exception):
    headers = _cors_headers(request.headers.get("origin"))
    return JSONResponse({"detail": str(exc)}, status_code=500, headers=headers)


# ── Static uploads (logo + documents) ─────────────────────
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")

# ── Routers ────────────────────────────────────────────────
app.include_router(auth.router)
app.include_router(payment.router)
app.include_router(chatbots.router)
app.include_router(pinecone_router)
app.include_router(admin.router)
app.include_router(crawlee_router)
app.include_router(scrape_router)


@app.get("/admin")
def admin_panel():
    return FileResponse(
        "admin_dashboard.html",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


@app.get("/health")
def health_check():
    return {"status": "ok", "version": "2.0.0"}


@app.get("/health/db")
def health_db():
    """Quick DB connectivity check for Render debugging."""
    try:
        with engine.connect() as conn:
            conn.exec_driver_sql("SELECT 1")
        return {"status": "ok", "database": "connected"}
    except Exception as exc:
        return JSONResponse(
            {"status": "error", "database": "failed", "detail": str(exc)},
            status_code=503,
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
