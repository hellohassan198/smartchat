import ssl
from urllib.parse import urlparse, urlunparse, parse_qsl, urlencode

from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from config import get_settings

settings = get_settings()


def _engine_url_and_connect_args(database_url: str):
    """
    Aiven / cloud MySQL need SSL. PyMySQL breaks on ?ssl=true (bool),
    so strip ssl query flags and pass a real SSLContext instead.
    Local MySQL (127.0.0.1 / localhost) stays without SSL.
    """
    parsed = urlparse(database_url)
    host = (parsed.hostname or "").lower()
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))

    wants_ssl = any(
        k.lower().startswith("ssl") for k in query
    ) or host not in ("", "127.0.0.1", "localhost")

    # Remove ssl-* query keys that confuse PyMySQL
    clean_query = {
        k: v for k, v in query.items()
        if not k.lower().startswith("ssl")
    }
    clean_url = urlunparse(parsed._replace(query=urlencode(clean_query)))

    connect_args = {"connect_timeout": 15}
    if wants_ssl and host not in ("127.0.0.1", "localhost"):
        # Aiven uses a custom CA chain; default verify fails on Render
        # ("self-signed certificate in certificate chain").
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        connect_args["ssl"] = ctx

    return clean_url, connect_args


_db_url, _connect_args = _engine_url_and_connect_args(settings.DATABASE_URL)

engine = create_engine(
    _db_url,
    connect_args=_connect_args,
    pool_pre_ping=True,
    pool_recycle=3600,
    pool_timeout=20,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

# Never print full URL (contains password)
print("DATABASE host =", urlparse(settings.DATABASE_URL).hostname)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
