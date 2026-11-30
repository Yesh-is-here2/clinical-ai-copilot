"""Admin command-line entry point: create the first admin user.

Phase 7 added login but no way to create the first account: there is
no public registration by design, and ``POST /auth/users`` needs an
admin to call it. This command is the bootstrap that closes that
loop. Run it inside the backend container (it needs the app's
``DATABASE_URL``):

    docker compose exec backend python -m app.cli create-admin --email admin@example.com
    docker compose exec backend python -m app.cli create-admin --email admin@example.com --full-name "Ada Lovelace"

The password is never a command-line argument (it would land in shell
history and the process list). It is read from a secure prompt
(``getpass``): entered twice, must match, at least 8 characters and
at most 72 bytes - the same rules as ``POST /auth/users``. The
command creates exactly one ADMIN user and never touches any other
row: an email that is already taken is rejected with a clear error
and nothing is overwritten. Nothing in the output ever contains the
password or its hash.

Exit codes are distinct per failure class (same convention as
``app.retrieval.cli``):

    0  success
    2  usage/validation error (bad email, password mismatch, too
       short, too long)
    3  an account already exists for the email - nothing is changed
    4  database/operational failure
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import sys
from collections.abc import Callable

from pydantic import TypeAdapter, ValidationError
from pydantic import EmailStr

from app.core.security import MAX_PASSWORD_BYTES, MIN_PASSWORD_LENGTH
from app.models.user import UserRole
from app.services.auth_service import DuplicateEmailError

EXIT_OK = 0
EXIT_VALIDATION_ERROR = 2
EXIT_DUPLICATE_EMAIL = 3
EXIT_DATABASE_ERROR = 4


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.cli",
        description=(
            "Admin commands for Clinical AI Copilot. Currently only "
            "'create-admin': create the first admin account so someone "
            "can log in (no public registration exists by design)."
        ),
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    create_admin_parser = subparsers.add_parser(
        "create-admin",
        help="Create one ADMIN user (the first-admin bootstrap).",
    )
    create_admin_parser.add_argument(
        "--email",
        required=True,
        help="Email address for the new admin account.",
    )
    create_admin_parser.add_argument(
        "--full-name",
        default=None,
        help="Display name for the new admin (optional).",
    )

    return parser


def _validate_email(email: str) -> str:
    """Validate the address with the same ``EmailStr`` rule the API
    uses. Returns the address as given; normalization (strip/lower)
    happens in ``AuthService.create_user``. Raises ``ValueError`` on
    an invalid address."""

    try:
        TypeAdapter(EmailStr).validate_python(email.strip())
    except ValidationError as exc:
        raise ValueError(f"Invalid email address: {email!r}.") from exc
    return email


def _prompt_password(
    prompt_fn: Callable[[str], str] | None = None,
) -> str:
    """Read the admin password from a secure prompt, twice. The
    password is never echoed, never logged, and never returned in any
    error message. Raises ``ValueError`` on empty, mismatched, too
    short, or too long input. ``prompt_fn`` is resolved at call time
    (not as a default argument) so tests can substitute it."""

    if prompt_fn is None:
        prompt_fn = getpass.getpass

    password = prompt_fn("Password: ")
    if not password:
        raise ValueError("Password must not be empty.")
    confirmation = prompt_fn("Confirm password: ")
    if password != confirmation:
        raise ValueError("Passwords do not match.")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(
            "Password must be at least "
            f"{MIN_PASSWORD_LENGTH} characters."
        )
    if len(password.encode("utf-8")) > MAX_PASSWORD_BYTES:
        raise ValueError(
            f"Password must be at most {MAX_PASSWORD_BYTES} bytes."
        )
    return password


async def _run_create_admin(
    email: str,
    full_name: str | None,
    password: str,
    session_factory: Callable[[], object] | None = None,
) -> dict[str, object]:
    """Create the ADMIN user and return its public summary. The
    session factory is injectable so unit tests can substitute a fake
    session; production callers leave it unset and the app's own
    ``AsyncSessionLocal`` is used (imported lazily so the runner, not
    the module import, owns the database dependency). Raises
    ``DuplicateEmailError`` when the email is taken."""

    if session_factory is None:
        from app.db.session import AsyncSessionLocal

        session_factory = AsyncSessionLocal

    from app.core.config import get_settings
    from app.services.auth_service import AuthService

    settings = get_settings()
    async with session_factory() as session:  # type: ignore[operator]
        service = AuthService(session, settings)
        user = await service.create_user(
            email=email,
            password=password,
            full_name=full_name,
            role=UserRole.ADMIN,
        )

    return {
        "email": user.email,
        "user_id": str(user.id),
        "role": user.role.value,
        "is_active": user.is_active,
    }


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "create-admin":
        try:
            email = _validate_email(args.email)
            password = _prompt_password()
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_VALIDATION_ERROR

        try:
            summary = asyncio.run(
                _run_create_admin(email, args.full_name, password)
            )
        except DuplicateEmailError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_DUPLICATE_EMAIL
        except Exception:
            print(
                "error: could not reach the database. Check "
                "DATABASE_URL and that Postgres is running.",
                file=sys.stderr,
            )
            return EXIT_DATABASE_ERROR

        print(json.dumps(summary, indent=2, sort_keys=True))
        return EXIT_OK

    parser.error(f"Unknown command '{args.command}'.")
    return EXIT_VALIDATION_ERROR  # pragma: no cover - argparse exits first


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
