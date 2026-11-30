"""Unit tests for the first-admin bootstrap CLI (``app.cli``).

No database is needed: ``_run_create_admin`` takes an injectable
session factory, and the fake session below drives the real
``AuthService.create_user`` (real bcrypt hashing, real duplicate
check) without ever touching Postgres. The password itself is never
asserted on, and no test prints one.
"""

import asyncio
import json
import uuid

import pytest

from app import cli
from app.core.security import verify_password
from app.models.user import UserRole
from app.services.auth_service import DuplicateEmailError


class _FakeResult:
    """Stand-in for a SQLAlchemy ``Result`` (only what
    ``UserRepository.get_by_email`` uses)."""

    def __init__(self, user):
        self._user = user

    def scalar_one_or_none(self):
        return self._user


class _FakeSession:
    """Minimal ``AsyncSession`` stand-in for ``AuthService`` +
    ``UserRepository``: lookup, insert, flush, commit."""

    def __init__(self, existing=None):
        self.existing = existing
        self.added = []
        self.committed = False
        self.rolled_back = False

    async def execute(self, stmt):
        return _FakeResult(self.existing)

    def add(self, obj):
        self.added.append(obj)

    async def flush(self):
        # Mimic the client-side column defaults SQLAlchemy applies on
        # flush (uuid primary key, is_active=True).
        for obj in self.added:
            if obj.id is None:
                obj.id = uuid.uuid4()
            if getattr(obj, "is_active", None) is None:
                obj.is_active = True

    async def commit(self):
        self.committed = True

    async def rollback(self):
        self.rolled_back = True

    async def get(self, model, pk):
        return None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _run(email, full_name=None, password="correct horse battery staple"):
    session = _FakeSession()
    summary = asyncio.run(
        cli._run_create_admin(
            email,
            full_name,
            password,
            session_factory=lambda: session,
        )
    )
    return session, summary


# ---------------------------------------------------------------------
# Creation: role, hashing, normalization
# ---------------------------------------------------------------------


def test_create_admin_success_creates_admin_with_hashed_password() -> None:
    session, summary = _run("Admin@Example.COM", full_name="Ada Lovelace")

    assert session.committed is True
    assert len(session.added) == 1

    user = session.added[0]
    assert user.role is UserRole.ADMIN
    assert user.email == "admin@example.com"
    assert user.full_name == "Ada Lovelace"
    assert user.is_active is True
    # Stored value is a bcrypt hash, never the plaintext.
    assert user.hashed_password != "correct horse battery staple"
    assert verify_password(
        "correct horse battery staple", user.hashed_password
    )
    assert not verify_password("wrong password", user.hashed_password)

    assert summary["email"] == "admin@example.com"
    assert summary["role"] == "admin"
    assert summary["is_active"] is True
    assert summary["user_id"] == str(user.id)


def test_create_admin_email_is_normalized_before_create() -> None:
    session, summary = _run("  Clinician@Example.com  ")

    assert session.added[0].email == "clinician@example.com"
    assert summary["email"] == "clinician@example.com"


# ---------------------------------------------------------------------
# Duplicate handling: rejected, nothing overwritten
# ---------------------------------------------------------------------


def test_create_admin_duplicate_rejected_without_overwrite() -> None:
    from app.models.user import User

    existing = User(
        email="admin@example.com",
        hashed_password="$2b$12$dummyhashdummyhashdummyhashdummyhashdummy12",
        full_name="Existing Admin",
        role=UserRole.ADMIN,
    )
    session = _FakeSession(existing=existing)

    with pytest.raises(DuplicateEmailError, match="already exists"):
        asyncio.run(
            cli._run_create_admin(
                "admin@example.com",
                None,
                "correct horse battery staple",
                session_factory=lambda: session,
            )
        )

    assert session.added == []
    assert session.committed is False


def test_main_duplicate_email_exits_3(
    capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _duplicate(*args, **kwargs):
        raise DuplicateEmailError(
            "An account already exists for admin@example.com."
        )

    monkeypatch.setattr(cli, "_run_create_admin", _duplicate)
    monkeypatch.setattr(cli, "_prompt_password", lambda: "password123")

    exit_code = cli.main(["create-admin", "--email", "admin@example.com"])

    assert exit_code == cli.EXIT_DUPLICATE_EMAIL
    captured = capsys.readouterr()
    assert "already exists" in captured.err
    assert "password123" not in captured.out
    assert "password123" not in captured.err


# ---------------------------------------------------------------------
# main(): success path and output hygiene
# ---------------------------------------------------------------------


def test_main_success_prints_summary_without_password(
    capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _created(*args, **kwargs):
        return {
            "email": "admin@example.com",
            "user_id": "00000000-0000-0000-0000-000000000001",
            "role": "admin",
            "is_active": True,
        }

    monkeypatch.setattr(cli, "_run_create_admin", _created)
    monkeypatch.setattr(cli, "_prompt_password", lambda: "s3cret-pw-123")

    exit_code = cli.main(
        ["create-admin", "--email", "admin@example.com",
         "--full-name", "Ada Lovelace"]
    )

    assert exit_code == cli.EXIT_OK
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["email"] == "admin@example.com"
    assert summary["role"] == "admin"
    # The password must never appear in any CLI output.
    assert "s3cret-pw-123" not in captured.out
    assert "s3cret-pw-123" not in captured.err


def test_main_database_error_exits_4_without_leaking_details(
    capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _boom(*args, **kwargs):
        raise RuntimeError("secret dsn postgresql://u:p@host/db")

    monkeypatch.setattr(cli, "_run_create_admin", _boom)
    monkeypatch.setattr(cli, "_prompt_password", lambda: "password123")

    exit_code = cli.main(["create-admin", "--email", "admin@example.com"])

    assert exit_code == cli.EXIT_DATABASE_ERROR
    captured = capsys.readouterr()
    assert "could not reach the database" in captured.err
    assert "postgresql://" not in captured.err
    assert "secret dsn" not in captured.err


# ---------------------------------------------------------------------
# main(): input validation
# ---------------------------------------------------------------------


def test_main_rejects_invalid_email(
    capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    called = {}

    async def _must_not_run(*args, **kwargs):
        called["ran"] = True
        return {}

    monkeypatch.setattr(cli, "_run_create_admin", _must_not_run)
    monkeypatch.setattr(cli, "_prompt_password", lambda: "password123")

    exit_code = cli.main(["create-admin", "--email", "not-an-email"])

    assert exit_code == cli.EXIT_VALIDATION_ERROR
    assert "ran" not in called
    captured = capsys.readouterr()
    assert "Invalid email address" in captured.err


def test_main_password_mismatch_exits_2(
    capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts = iter(["password123", "different456"])
    monkeypatch.setattr(
        cli.getpass, "getpass", lambda prompt="": next(prompts)
    )

    exit_code = cli.main(["create-admin", "--email", "admin@example.com"])

    assert exit_code == cli.EXIT_VALIDATION_ERROR
    captured = capsys.readouterr()
    assert "do not match" in captured.err


def test_main_password_too_short_exits_2(
    capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        cli.getpass, "getpass", lambda prompt="": "short"
    )

    exit_code = cli.main(["create-admin", "--email", "admin@example.com"])

    assert exit_code == cli.EXIT_VALIDATION_ERROR
    captured = capsys.readouterr()
    assert "at least 8 characters" in captured.err


def test_prompt_password_rejects_overlong_password(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    long_password = "x" * 73
    monkeypatch.setattr(
        cli.getpass, "getpass", lambda prompt="": long_password
    )

    with pytest.raises(ValueError, match="at most 72 bytes"):
        cli._prompt_password()


def test_prompt_password_rejects_empty_password(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt="": "")

    with pytest.raises(ValueError, match="must not be empty"):
        cli._prompt_password()


def test_create_admin_requires_email_argument() -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["create-admin"])

    assert excinfo.value.code == 2
