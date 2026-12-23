#!/usr/bin/env python3
"""
Automated Angel One SmartAPI Session Generator.
Generates daily JWT and Feed tokens using TOTP 2FA before market open (8:45 AM IST)
and saves them to the .env file for continuous 24/7 cloud operation.
"""

import os
import sys
import time
import shutil
import tempfile
import threading
import argparse
import logging
from pathlib import Path
from contextlib import contextmanager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("angel_auto_login")

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
_ENV_THREAD_LOCK = threading.Lock()
_TOKEN_KEYS = ("ANGEL_JWT_TOKEN=", "ANGEL_FEED_TOKEN=")


def load_env_variables():
    """Loads variables from .env if available."""
    try:
        from dotenv import load_dotenv
        load_dotenv(ENV_PATH)
    except ImportError:
        pass


@contextmanager
def _env_file_lock(env_file_path: Path, timeout_seconds: float = 10.0, stale_seconds: float = 30.0):
    """Cross-process + in-process lock protecting .env read-modify-write."""
    lock_path = env_file_path.with_name(f"{env_file_path.name}.lock")
    with _ENV_THREAD_LOCK:
        deadline = time.monotonic() + timeout_seconds
        acquired = False
        while time.monotonic() < deadline:
            try:
                fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode("ascii", errors="ignore"))
                os.close(fd)
                acquired = True
                break
            except FileExistsError:
                try:
                    age = time.time() - lock_path.stat().st_mtime
                    if age > stale_seconds:
                        lock_path.unlink(missing_ok=True)
                        continue
                except OSError:
                    pass
                time.sleep(0.05)
        if not acquired:
            raise TimeoutError(f"Could not acquire lock for {env_file_path} within {timeout_seconds}s")
        try:
            yield
        finally:
            try:
                lock_path.unlink(missing_ok=True)
            except OSError:
                pass


def _read_existing_env_lines(env_file_path: Path) -> list:
    with open(env_file_path, "r", encoding="utf-8") as f:
        return f.readlines()


def update_env_file(env_file_path: Path, jwt_token: str, feed_token: str) -> bool:
    """
    Atomically updates ANGEL_JWT_TOKEN and ANGEL_FEED_TOKEN in `env_file_path`
    under a cross-process lock, preserving all other keys and keeping a .bak backup.
    """
    env_file_path = Path(env_file_path)
    tmp_path = None
    try:
        with _env_file_lock(env_file_path):
            lines = []
            has_non_token_keys = False
            if env_file_path.exists():
                orig_size = env_file_path.stat().st_size
                lines = _read_existing_env_lines(env_file_path)
                if orig_size > 0 and not any(line.strip() for line in lines):
                    logger.error(
                        f"Refusing to overwrite {env_file_path}: file size is {orig_size} bytes but read returned empty."
                    )
                    return False
                has_non_token_keys = any(
                    "=" in line and not line.strip().startswith("#") and not line.strip().startswith(_TOKEN_KEYS)
                    for line in lines
                )
            new_lines = []
            jwt_found = False
            feed_found = False
            existing_jwt = None
            existing_feed = None

            for line in lines:
                stripped = line.strip()
                if stripped.startswith("ANGEL_JWT_TOKEN="):
                    existing_jwt = stripped.split("=", 1)[1]
                    new_lines.append(f"ANGEL_JWT_TOKEN={jwt_token}\n")
                    jwt_found = True
                elif stripped.startswith("ANGEL_FEED_TOKEN="):
                    existing_feed = stripped.split("=", 1)[1]
                    new_lines.append(f"ANGEL_FEED_TOKEN={feed_token}\n")
                    feed_found = True
                else:
                    new_lines.append(line if line.endswith("\n") else f"{line}\n")

            if jwt_found and feed_found and existing_jwt == jwt_token and existing_feed == feed_token:
                logger.debug(f"Angel One tokens unchanged in {env_file_path}; skipping write.")
                return True

            if has_non_token_keys:
                bak_path = env_file_path.with_name(f"{env_file_path.name}.bak")
                try:
                    shutil.copy2(env_file_path, bak_path)
                except OSError as ex:
                    logger.debug(f"Could not update backup {bak_path}: {ex}")

            if not jwt_found:
                new_lines.append(f"ANGEL_JWT_TOKEN={jwt_token}\n")
            if not feed_found:
                new_lines.append(f"ANGEL_FEED_TOKEN={feed_token}\n")

            env_file_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(env_file_path.parent),
                prefix=f".{env_file_path.name}.tmp.",
                delete=False,
            ) as tmp_f:
                tmp_path = Path(tmp_f.name)
                tmp_f.writelines(new_lines)
                tmp_f.flush()
                os.fsync(tmp_f.fileno())

            last_err = None
            for attempt in range(5):
                try:
                    os.replace(tmp_path, env_file_path)
                    tmp_path = None
                    last_err = None
                    break
                except PermissionError as ex:
                    last_err = ex
                    time.sleep(0.05 * (attempt + 1))
            if last_err is not None:
                raise last_err

        logger.info(f"Successfully updated Angel One tokens in {env_file_path}")
        return True
    except Exception as e:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        logger.error(f"Failed to update .env file: {e}")
        return False

def generate_angel_session(
    api_key: str,
    client_code: str,
    pin: str,
    totp_key: str,
    mock_jwt: str = None,
    mock_feed: str = None
) -> tuple:
    """
    Generates Angel One JWT and Feed tokens using TOTP.
    If mock tokens are provided, returns them directly for dry-run/testing.
    """
    if mock_jwt and mock_feed:
        logger.info("Using mock Angel One session tokens.")
        return mock_jwt, mock_feed

    if not api_key or not client_code:
        raise ValueError("Missing ANGEL_API_KEY or ANGEL_CLIENT_CODE.")
    if not pin or not totp_key:
        raise ValueError("Missing ANGEL_PIN or ANGEL_TOTP_KEY for automated login.")

    try:
        import pyotp
        import time, urllib.request, email.utils
        timestamp = int(time.time())
        try:
            req = urllib.request.Request("https://www.google.com", method="HEAD")
            with urllib.request.urlopen(req, timeout=3) as resp:
                d_str = resp.headers.get("Date")
                if d_str:
                    timestamp = int(email.utils.parsedate_to_datetime(d_str).timestamp())
        except Exception:
            pass
        totp = pyotp.TOTP(totp_key).at(timestamp)
        logger.info(f"Generated Angel One TOTP successfully: {totp[:2]}**** (timestamp {timestamp})")
    except Exception as e:
        raise RuntimeError(f"Failed to compute TOTP: {e}")

    try:
        from SmartApi import SmartConnect
        smart_api = SmartConnect(api_key=api_key)
        data = smart_api.generateSession(client_code, pin, totp)
        if data and data.get("status") and "data" in data:
            jwt = data["data"]["jwtToken"]
            feed = data["data"]["feedToken"]
            logger.info("Angel One session tokens generated successfully.")
            return jwt, feed
        else:
            msg = data.get("message", "Unknown error") if data else "No response"
            raise RuntimeError(f"Angel One session failed: {msg}")
    except Exception as e:
        logger.error(f"Error during SmartAPI session generation: {e}")
        raise

def main():
    parser = argparse.ArgumentParser(description="Automated Angel One Session Generator")
    parser.add_argument("--dry-run", action="store_true", help="Simulate session without network calls")
    parser.add_argument("--mock-jwt", type=str, default=None, help="Mock JWT token")
    parser.add_argument("--mock-feed", type=str, default=None, help="Mock Feed token")
    parser.add_argument("--env-file", type=str, default=str(ENV_PATH), help="Target .env file path")
    args = parser.parse_args()

    load_env_variables()

    api_key = os.environ.get("ANGEL_API_KEY", "")
    client_code = os.environ.get("ANGEL_CLIENT_CODE", "")
    pin = os.environ.get("ANGEL_PIN", "")
    totp_key = os.environ.get("ANGEL_TOTP_KEY", "")

    target_env = Path(args.env_file)

    if args.dry_run:
        jwt = args.mock_jwt or "mock_angel_jwt_12345"
        feed = args.mock_feed or "mock_angel_feed_67890"
        update_env_file(target_env, jwt, feed)
        logger.info("Angel One dry-run session completed successfully.")
        return 0

    try:
        jwt, feed = generate_angel_session(api_key, client_code, pin, totp_key, mock_jwt=args.mock_jwt, mock_feed=args.mock_feed)
        update_env_file(target_env, jwt, feed)
        logger.info("Angel One token refresh completed.")
        return 0
    except Exception as e:
        logger.error(f"Angel One token refresh failed: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main() or 0)
