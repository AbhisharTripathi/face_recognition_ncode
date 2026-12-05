"""Development helper: seed a tenant and print a HS256 JWT for the Tkinter client.

Usage: JWT_SECRET=dev-secret python backend/scripts/dev_token.py
Never use this helper to mint production tokens.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jwt  # noqa: E402

from app.config import load_settings  # noqa: E402
from app.db.sqlite import Database  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tenant", default="sutram-main")
    parser.add_argument("--name", default="Sutram Main")
    parser.add_argument("--days", type=int, default=1)
    args = parser.parse_args()

    settings = load_settings()
    if not settings.jwt_secret:
        raise SystemExit("set JWT_SECRET first, e.g. $env:JWT_SECRET='dev-secret'")
    db = Database(settings.db_path)
    try:
        db.ensure_tenant(args.tenant, args.name)
    finally:
        db.close()
    now = datetime.now(timezone.utc)
    token = jwt.encode(
        {
            "tenant_id": args.tenant,
            "sub": "dev-kiosk",
            "iat": now,
            "exp": now + timedelta(days=args.days),
        },
        settings.jwt_secret,
        algorithm="HS256",
    )
    print(f"tenant: {args.tenant}")
    print(f"CLIENT_JWT={token}")


if __name__ == "__main__":
    main()