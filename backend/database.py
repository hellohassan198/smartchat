import os
import ssl
from urllib.parse import urlparse

from sqlalchemy import create_engine
from sqlalchemy.engine import URL
from sqlalchemy.engine.url import make_url
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from config import get_settings

settings = get_settings()


def _ssl_connect_args(host: str) -> dict:
    connect_args = {"connect_timeout": 15}
    h = (host or "").lower()
    if h and h not in ("127.0.0.1", "localhost"):
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        connect_args["ssl"] = ctx
    return connect_args


def _build_url() -> URL:
    """
    Prefer separate DB_* env vars (avoids URL password parsing bugs
    with characters like '-' in Aiven passwords).
    Fallback: DATABASE_URL.
    """
    host = (os.getenv("DB_HOST") or "").strip()
    password = os.getenv("DB_PASSWORD")  # keep exact; only strip ends
    if password is not None:
        password = password.strip()

    if host and password:
        port_raw = (os.getenv("DB_PORT") or "28988").strip()
        try:
            port = int(port_raw)
        except ValueError as exc:
            raise RuntimeError(
                f"DB_PORT must be a number like 28988, got {port_raw!r}. "
                "Check Render env: DB_HOST / DB_PORT / DB_USER / DB_PASSWORD / DB_NAME are not swapped."
            ) from exc
        return URL.create(
            drivername="mysql+pymysql",
            username=(os.getenv("DB_USER") or "avnadmin").strip(),
            password=password,
            host=host,
            port=port,
            database=(os.getenv("DB_NAME") or "defaultdb").strip(),
        )

    raw = (settings.DATABASE_URL or "").strip()
    if not raw:
        raise RuntimeError(
            "Set DB_HOST + DB_PASSWORD (recommended) or DATABASE_URL"
        )

    # make_url decodes percent-encoding correctly; drop ssl query flags
    u = make_url(raw)
    return URL.create(
        drivername=u.drivername,
        username=u.username,
        password=u.password,
        host=u.host,
        port=u.port,
        database=u.database,
    )


_db_url = _build_url()
_connect_args = _ssl_connect_args(_db_url.host or "")

engine = create_engine(
    _db_url,
    connect_args=_connect_args,
    pool_pre_ping=True,
    pool_recycle=3600,
    pool_timeout=20,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

print(
    "DATABASE host =",
    _db_url.host,
    "user =",
    _db_url.username,
    "db =",
    _db_url.database,
)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
