"""Idempotent PostgreSQL seed utilities and password-prompted admin bootstrap CLI (zero hardcoded passwords)."""

from __future__ import annotations

import argparse
import getpass
import os
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from database.models import Role, User, UserRole
from database.session import db_session_scope

DEFAULT_ROLES: tuple[tuple[str, str], ...] = (
    ("standard_user", "Authenticated listener: own library, analysis jobs, playlists, and reports"),
    ("admin", "Platform administrator: queue monitoring, health checks, non-sensitive audit logs, account controls"),
)


def seed_roles(session: Session) -> dict[str, Role]:
    """Ensure baseline RBAC roles exist idempotently without disturbing user data."""
    roles_out: dict[str, Role] = {}
    for name, desc in DEFAULT_ROLES:
        existing = session.scalar(select(Role).where(Role.name == name))
        if existing is None:
            existing = Role(name=name, description=desc)
            session.add(existing)
            session.flush()
        roles_out[name] = existing
    return roles_out


def bootstrap_admin_user(
    session: Session,
    email: str,
    password: str,
    full_name: str = "Platform Administrator",
) -> User:
    """Create or promote an administrator account without hardcoded credentials."""
    from backend.security.auth import hash_password

    clean_email = email.strip().lower()
    if "@" not in clean_email or len(password) < 12:
        raise ValueError("Admin email must be valid and password must be at least 12 characters.")

    roles = seed_roles(session)
    user = session.scalar(select(User).where(User.email == clean_email))
    if user is None:
        user = User(
            email=clean_email,
            full_name=full_name.strip() or "Platform Administrator",
            password_hash=hash_password(password),
            role="admin",
            is_active=True,
        )
        session.add(user)
        session.flush()
    else:
        user.role = "admin"
        user.is_active = True

    admin_role = roles["admin"]
    link = session.scalar(
        select(UserRole).where(UserRole.user_id == user.user_id, UserRole.role_id == admin_role.role_id)
    )
    if link is None:
        session.add(UserRole(user_id=user.user_id, role_id=admin_role.role_id))
    session.flush()
    return user


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Seed baseline roles and optionally bootstrap an admin user.")
    parser.add_argument("--seed-only", action="store_true", help="Seed baseline roles only.")
    parser.add_argument("--admin-email", type=str, help="Administrator email to create/promote.")
    parser.add_argument("--admin-name", type=str, default="Platform Administrator")
    parser.add_argument(
        "--admin-password-env",
        type=str,
        default="ADMIN_BOOTSTRAP_PASSWORD",
        help="Environment variable supplying initial password (prompts interactively if unset).",
    )
    args = parser.parse_args(argv)

    with db_session_scope() as session:
        seed_roles(session)
        if not args.seed_only and args.admin_email:
            pw = os.getenv(args.admin_password_env) or getpass.getpass("Admin password (>=12 chars): ")
            user = bootstrap_admin_user(session, email=args.admin_email, password=pw, full_name=args.admin_name)
            print(f"Bootstrapped admin user id={user.user_id} email={user.email}")
        else:
            print("Seeded baseline RBAC roles idempotently.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
