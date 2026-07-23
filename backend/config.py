from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    # Optional if DB_HOST + DB_PASSWORD are set (safer for Aiven passwords)
    DATABASE_URL: str = ""
    SECRET_KEY: str
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    ADMIN_EMAIL:    str = "admin@panel.com"
    ADMIN_PASSWORD: str = "admin123"
    ADMIN_SECRET:   str = ""   # falls back to SECRET_KEY + "_admin" if blank
    GMAIL_USER:         str = "hamzanadeemc@gmail.com"
    GMAIL_APP_PASSWORD: str = ""
    
    class Config:
        env_file = ".env"
        extra = "ignore"

@lru_cache()
def get_settings():
    return Settings()
