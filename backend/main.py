import os
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from database import Base, engine
from routers import auth, chatbots, payment, admin     
from pinecone_ingest import router as pinecone_router
from crawlee_ingest import router as crawlee_router
from crawlee_scrape import router as scrape_router


app = FastAPI(title="SmartChat API", version="2.0.0")


@app.on_event("startup")
def _create_tables():
    # Don't crash the whole process if DB is briefly unreachable
    try:
        Base.metadata.create_all(bind=engine)
        print("DB tables ready")
    except Exception as exc:
        print("WARNING: create_all failed:", exc)

# ── CORS ───────────────────────────────────────────────────
# Local defaults + FRONTEND_ORIGINS (comma-separated) for Vercel/production
_default_origins = [
    "http://localhost:5173",
    "http://localhost:3000",
    "http://127.0.0.1:5173",
    "http://localhost:8080",
    "http://127.0.0.1:8080",
    "http://localhost",
    "http://127.0.0.1",
    "null",
]
_extra = [o.strip().rstrip("/") for o in os.getenv("FRONTEND_ORIGINS", "").split(",") if o.strip()]
# Always allow the production Vercel app even if env is missing/mis-typed
_builtin_prod = ["https://smartchat-mu.vercel.app"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_default_origins + _extra + _builtin_prod,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)