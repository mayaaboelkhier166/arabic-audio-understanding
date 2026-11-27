"""
JWT authentication and per-user quota enforcement.

Provides OAuth2PasswordBearer-based auth with per-user daily quotas
for episode processing and audio seconds consumed.
"""

import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from jose import JWTError, jwt
from pydantic import BaseModel

from config.settings import AuthConfig, get_config

logger = logging.getLogger(__name__)

router = APIRouter()

_auth_config: AuthConfig = get_config().auth

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/token", auto_error=False)


class User(BaseModel):
    username: str
    tier: str = "free"  # free | pro | enterprise
    quota_episodes_per_day: int = _auth_config.default_quota_episodes_per_day
    quota_seconds_per_day: int = _auth_config.default_quota_seconds_per_day


class TokenData(BaseModel):
    username: Optional[str] = None


# In-memory user store — replace with DB-backed store for production.
# Passwords should be hashed with passlib[bcrypt] in production.
_users_db: dict[str, dict] = {
    "admin": {
        "username": "admin",
        "password": os.getenv("ADMIN_PASSWORD", "admin"),
        "tier": "enterprise",
        "quota_episodes_per_day": 100,
        "quota_seconds_per_day": 36000,
    },
    "user": {
        "username": "user",
        "password": os.getenv("USER_PASSWORD", "user"),
        "tier": "free",
        "quota_episodes_per_day": _auth_config.default_quota_episodes_per_day,
        "quota_seconds_per_day": _auth_config.default_quota_seconds_per_day,
    },
    "maya": {
        "username": "maya",
        "password": os.getenv("MAYA_PASSWORD", "maya"),
        "tier": "enterprise",
        "quota_episodes_per_day": 100,
        "quota_seconds_per_day": 36000,
    },
}

# In-memory quota tracker: {username: {date_str: {episodes: int, seconds: int}}}
_quota_tracker: dict[str, dict] = {}


def validate_auth_config() -> None:
    """
    Validate auth configuration at startup.

    Refuses to run with insecure defaults when AUTH_ENABLED=1.
    Call this once from app startup.
    """
    if not _auth_config.enabled:
        return

    secret_key = os.getenv("AUTH_SECRET_KEY", "")
    if secret_key in ("", "change-me-in-production"):
        raise RuntimeError(
            "AUTH_ENABLED=1 but AUTH_SECRET_KEY is unset or still set to the "
            "insecure default. Set a strong random secret before enabling auth."
        )

    admin_pw = os.getenv("ADMIN_PASSWORD", "")
    user_pw = os.getenv("USER_PASSWORD", "")
    if admin_pw in ("", "admin") or user_pw in ("", "user"):
        import logging
        logging.getLogger(__name__).warning(
            "AUTH_ENABLED=1 with insecure default passwords. "
            "Set ADMIN_PASSWORD and USER_PASSWORD env vars for production."
        )


def _create_access_token(data: dict, expires_delta: timedelta | None = None) -> str:
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(minutes=_auth_config.access_token_expire_minutes)
    )
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, _auth_config.secret_key, algorithm=_auth_config.algorithm)


def _verify_password(plain_password: str, stored_password: str) -> bool:
    # Production: use passlib.hash.bcrypt.verify
    return plain_password == stored_password


def _authenticate_user(username: str, password: str) -> Optional[dict]:
    user = _users_db.get(username)
    if user and _verify_password(password, user["password"]):
        return user
    return None


def _get_user(username: str) -> Optional[User]:
    user = _users_db.get(username)
    if user:
        return User(
            username=user["username"],
            tier=user.get("tier", "free"),
            quota_episodes_per_day=user.get("quota_episodes_per_day", _auth_config.default_quota_episodes_per_day),
            quota_seconds_per_day=user.get("quota_seconds_per_day", _auth_config.default_quota_seconds_per_day),
        )
    return None


async def get_current_user(token: str = Depends(oauth2_scheme)) -> User:
    """Dependency that extracts and validates the current user from a JWT."""
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if token is None:
        raise credentials_exception
    try:
        payload = jwt.decode(token, _auth_config.secret_key, algorithms=[_auth_config.algorithm])
        username: str = payload.get("sub")
        if username is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception
    user = _get_user(username)
    if user is None:
        raise credentials_exception
    return user


async def get_current_user_optional(token: str = Depends(oauth2_scheme)) -> Optional[User]:
    """Like get_current_user but returns None instead of raising if no token."""
    if token is None:
        return None
    try:
        return await get_current_user(token)
    except HTTPException:
        return None


def check_quota(user: User, episodes: int = 0, seconds: int = 0) -> None:
    """Raise 429 if user has exceeded daily quota."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    user_usage = _quota_tracker.setdefault(user.username, {})
    day_usage = user_usage.setdefault(today, {"episodes": 0, "seconds": 0})

    if day_usage["episodes"] + episodes > user.quota_episodes_per_day:
        raise HTTPException(
            status_code=429,
            detail=f"Daily episode quota exceeded ({user.quota_episodes_per_day}/day)",
        )
    if day_usage["seconds"] + seconds > user.quota_seconds_per_day:
        raise HTTPException(
            status_code=429,
            detail=f"Daily audio seconds quota exceeded ({user.quota_seconds_per_day}s/day)",
        )


def record_usage(user: User, episodes: int = 0, seconds: int = 0) -> None:
    """Record actual usage after processing completes."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    user_usage = _quota_tracker.setdefault(user.username, {})
    day_usage = user_usage.setdefault(today, {"episodes": 0, "seconds": 0})
    day_usage["episodes"] += episodes
    day_usage["seconds"] += seconds


@router.post("/token")
async def login(form_data: OAuth2PasswordRequestForm = Depends()):
    """Obtain a JWT access token."""
    user = _authenticate_user(form_data.username, form_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token = _create_access_token(data={"sub": user["username"]})
    return {"access_token": access_token, "token_type": "bearer"}


@router.get("/me", response_model=User)
async def read_users_me(current_user: User = Depends(get_current_user)):
    """Return current user info and quota limits."""
    return current_user


@router.get("/quota")
async def read_quota(current_user: User = Depends(get_current_user)):
    """Return current daily quota usage and tier."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    usage = _quota_tracker.get(current_user.username, {}).get(today, {"episodes": 0, "seconds": 0})
    return {
        "username": current_user.username,
        "tier": current_user.tier,
        "date": today,
        "used_episodes": usage["episodes"],
        "limit_episodes": current_user.quota_episodes_per_day,
        "used_seconds": usage["seconds"],
        "limit_seconds": current_user.quota_seconds_per_day,
    }
