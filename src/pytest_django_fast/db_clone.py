"""Automatic PostgreSQL worker database cloning using ``STRATEGY FILE_COPY``.

PostgreSQL 15+ defaults ``CREATE DATABASE ... TEMPLATE`` to ``STRATEGY WAL_LOG``,
which streams every page through WAL and is ~5-7x slower than ``FILE_COPY`` on
ephemeral / tmpfs test databases. This module ensures every pre-fork worker
database ``<template_db>_gw0..gw{N-1}`` exists and matches the current
migration fingerprint before ``os.fork()`` by cloning the migrated, snapshotted
template database with ``FILE_COPY`` (falling back to the default strategy on
PostgreSQL <15).

Supports optional database-name isolation (``db_suffix`` / ``--fast-db-suffix``)
so concurrent runs or parallel agents sharing one PostgreSQL server never
collide on database names or terminate each other's connections.

Works with both ``psycopg`` (v3) and ``psycopg2`` without requiring either as an
explicit package dependency.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from django.db import connections

from pytest_django_fast.db_reset import (
    db_matches_migrations,
    ensure_snapshot,
    fast_reset_db,
    install_fast_db_patches,
    migration_fingerprint,
    vacuum_bloated_tables,
)

_PG_MAX_IDENT_BYTES = 63
_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_]+")


def resolve_db_suffix(
    raw: str | None,
    *,
    rootpath: str | Path | None = None,
) -> tuple[str | None, bool]:
    """Resolve a ``--fast-db-suffix`` specification into ``(suffix, ephemeral)``.

    * ``None`` / empty: ``(None, False)`` (standard ``<test_db>_gw{i}`` names).
    * ``"auto"`` / ``"worktree"``: deterministic ``wt_<hash8>`` derived from
      ``rootpath`` so each checkout/worktree gets isolated reusable DBs.
    * ``"ephemeral"`` / ``"pid"``: per-process ``pid_<pid>`` suffix; callers
      should drop these databases at the end of the session.
    * Any other non-empty string: sanitized alphanumeric/underscore suffix.
    """
    if raw is None:
        return None, False
    val = raw.strip()
    if not val:
        return None, False
    lower = val.lower()
    if lower in ("auto", "worktree"):
        base_dir = Path(rootpath).resolve() if rootpath is not None else Path.cwd().resolve()
        digest = hashlib.sha256(str(base_dir).encode("utf-8")).hexdigest()[:8]
        return f"wt_{digest}", False
    if lower in ("ephemeral", "pid"):
        return f"pid_{os.getpid()}", True
    sanitized = _SANITIZE_RE.sub("_", val).strip("_").lower()
    if not sanitized:
        raise ValueError(f"Invalid database suffix: {raw!r}")
    return sanitized, False


def _fit_pg_ident(base: str, suffix: str, *, reserve_bytes: int = 0) -> str:
    """Combine ``base`` and ``suffix`` while respecting PG's 63-byte limit."""
    limit = _PG_MAX_IDENT_BYTES - reserve_bytes
    candidate = f"{base}_{suffix}" if suffix else base
    if len(candidate.encode("utf-8")) <= limit:
        return candidate

    digest = hashlib.sha256(candidate.encode("utf-8")).hexdigest()[:8]
    tail = f"_{suffix}_{digest}" if suffix else f"_{digest}"
    tail_bytes = len(tail.encode("utf-8"))
    if tail_bytes >= limit:
        return f"t_{digest}"[:limit]
    prefix_budget = limit - tail_bytes
    prefix = base.encode("utf-8")[:prefix_budget].decode("utf-8", errors="ignore").rstrip("_")
    return f"{prefix}{tail}" if prefix else f"t{tail}"


def _open_db_connection(conn, dbname: str) -> Any:
    """Open an autocommit raw driver connection to ``dbname``."""
    params = dict(conn.get_connection_params())
    params["dbname"] = dbname
    # Strip Django-internal kwargs not accepted by raw driver connect().
    for extra in ("cursor_factory", "context", "prepare_threshold"):
        params.pop(extra, None)

    db_mod = conn.Database
    try:
        # psycopg (v3) accepts autocommit=True directly.
        return db_mod.connect(**params, autocommit=True)
    except TypeError:
        # psycopg2 sets autocommit on the connection object after connect().
        raw = db_mod.connect(**params)
        raw.autocommit = True
        return raw


def _open_maintenance_connection(conn) -> Any:
    """Open an autocommit connection to the PostgreSQL ``postgres`` maintenance DB."""
    return _open_db_connection(conn, "postgres")


def _db_matches_hash(conn, db_name: str, expected_hash: str) -> bool:
    """Return True if ``db_name`` has ``_test_snapshot._meta_ready`` matching ``expected_hash``."""
    raw = None
    try:
        raw = _open_db_connection(conn, db_name)
        with raw.cursor() as cur:
            cur.execute("SELECT mig_hash FROM _test_snapshot._meta_ready LIMIT 1")
            row = cur.fetchone()
            return row is not None and row[0] == expected_hash
    except Exception:
        return False
    finally:
        if raw is not None:
            with contextlib.suppress(Exception):
                raw.close()


def _quote_ident(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _base_test_db_name(alias: str) -> str:
    from django.conf import settings

    db_cfg = settings.DATABASES[alias]
    test_name = (db_cfg.get("TEST") or {}).get("NAME")
    if test_name:
        return str(test_name)
    return f"test_{db_cfg['NAME']}"


def template_db_name(
    alias: str,
    *,
    db_suffix: str | None = None,
    n_workers: int = 1,
) -> str:
    """Return the PostgreSQL template test DB name for ``alias``."""
    base = _base_test_db_name(alias)
    if not db_suffix:
        return base
    reserve = len(f"_gw{max(n_workers - 1, 0)}") if n_workers > 0 else 0
    return _fit_pg_ident(base, db_suffix, reserve_bytes=reserve)


def worker_db_name(
    alias: str,
    worker_id: int,
    *,
    db_suffix: str | None = None,
    n_workers: int = 1,
) -> str:
    """Return the PostgreSQL worker DB name for ``alias`` and ``worker_id``."""
    tmpl = template_db_name(alias, db_suffix=db_suffix, n_workers=max(n_workers, worker_id + 1))
    return f"{tmpl}_gw{worker_id}"


def _pg_aliases(aliases: Sequence[str] | None) -> list[str]:
    from django.conf import settings

    if aliases is not None:
        return [alias for alias in aliases if connections[alias].vendor == "postgresql"]
    return [
        alias
        for alias, cfg in settings.DATABASES.items()
        if not (cfg.get("TEST") or {}).get("MIRROR") and connections[alias].vendor == "postgresql"
    ]


def ensure_worker_databases(
    n_workers: int,
    *,
    create_db: bool = False,
    aliases: Sequence[str] | None = None,
    on_template_ready: Callable[[str], None] | None = None,
    pytest_config: Any = None,
    db_suffix: str | None = None,
    use_fast_db: bool = True,
) -> None:
    """Ensure ``<template_db>_gw0..gw{n_workers - 1}`` exist and match current migrations.

    When ``create_db`` is False and every worker database already exists with a
    matching migration fingerprint, this returns after lightweight metadata
    checks (~2-10ms). Otherwise it ensures the template database is freshly
    migrated and snapshotted (dropping and rebuilding on mismatch rather than
    migrating in place), invokes ``on_template_ready(alias)`` if given, and
    ``FILE_COPY``-clones every missing or stale worker database.
    """
    if use_fast_db:
        install_fast_db_patches(patch_keepdb=True, patch_transactional_teardown=False)

    for alias in _pg_aliases(aliases):
        conn = connections[alias]
        _ensure_alias_worker_dbs(
            alias,
            conn,
            n_workers=n_workers,
            create_db=create_db,
            on_template_ready=on_template_ready,
            pytest_config=pytest_config,
            db_suffix=db_suffix,
            use_fast_db=use_fast_db,
        )


def drop_worker_databases(
    n_workers: int,
    *,
    aliases: Sequence[str] | None = None,
    db_suffix: str | None = None,
    include_template: bool = True,
) -> None:
    """Terminate connections and drop worker (and optionally template) PostgreSQL DBs."""
    for alias in _pg_aliases(aliases):
        conn = connections[alias]
        tmpl = template_db_name(alias, db_suffix=db_suffix, n_workers=n_workers)
        names = [f"{tmpl}_gw{i}" for i in range(n_workers)]
        if include_template:
            names.append(tmpl)

        admin_conn = _open_maintenance_connection(conn)
        try:
            with admin_conn.cursor() as cur:
                cur.execute(
                    "SELECT datname FROM pg_database WHERE datname = ANY(%s)",
                    (names,),
                )
                existing = {row[0] for row in cur.fetchall()}
                for db_name in names:
                    if db_name not in existing:
                        continue
                    cur.execute(
                        "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                        "WHERE datname = %s AND pid <> pg_backend_pid()",
                        (db_name,),
                    )
                    cur.execute(f"DROP DATABASE IF EXISTS {_quote_ident(db_name)}")
        finally:
            with contextlib.suppress(Exception):
                admin_conn.close()


def _ensure_alias_worker_dbs(
    alias: str,
    conn,
    *,
    n_workers: int,
    create_db: bool,
    on_template_ready: Callable[[str], None] | None,
    pytest_config: Any = None,
    db_suffix: str | None = None,
    use_fast_db: bool = True,
) -> None:
    from django.conf import settings

    orig_name = settings.DATABASES[alias]["NAME"]
    cfg_test = settings.DATABASES[alias].get("TEST")
    orig_cfg_test_name = cfg_test.get("NAME") if isinstance(cfg_test, dict) else None
    had_cfg_test = isinstance(cfg_test, dict)
    had_cfg_test_name = isinstance(cfg_test, dict) and "NAME" in cfg_test

    conn_test = conn.settings_dict.get("TEST")
    orig_conn_test_name = conn_test.get("NAME") if isinstance(conn_test, dict) else None
    had_conn_test = isinstance(conn_test, dict)
    had_conn_test_name = isinstance(conn_test, dict) and "NAME" in conn_test

    tmpl_name = template_db_name(alias, db_suffix=db_suffix, n_workers=n_workers)
    wanted = [f"{tmpl_name}_gw{i}" for i in range(n_workers)]
    expected_hash = migration_fingerprint() if use_fast_db else ""

    admin_conn = _open_maintenance_connection(conn)
    try:
        with admin_conn.cursor() as cur:
            cur.execute(
                "SELECT datname FROM pg_database WHERE datname = ANY(%s)",
                ([tmpl_name, *wanted],),
            )
            existing = {row[0] for row in cur.fetchall()}

        if create_db:
            targets = list(wanted)
        elif use_fast_db:
            targets = [
                name
                for name in wanted
                if name not in existing or not _db_matches_hash(conn, name, expected_hash)
            ]
        else:
            targets = [name for name in wanted if name not in existing]

        if not targets:
            return

        template_valid = (
            not create_db
            and tmpl_name in existing
            and (not use_fast_db or _db_matches_hash(conn, tmpl_name, expected_hash))
        )

        # Temporarily target tmpl_name for template build / cleanup.
        settings.DATABASES[alias].setdefault("TEST", {})["NAME"] = tmpl_name
        conn.settings_dict.setdefault("TEST", {})["NAME"] = tmpl_name

        with _unblock_django_db(pytest_config):
            if not template_valid:
                if tmpl_name in existing:
                    with admin_conn.cursor() as cur:
                        cur.execute(
                            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                            "WHERE datname = %s AND pid <> pg_backend_pid()",
                            (tmpl_name,),
                        )
                conn.close()
                conn.creation.create_test_db(verbosity=0, autoclobber=True, keepdb=False)
                if use_fast_db:
                    ensure_snapshot(alias)
                if on_template_ready is not None:
                    on_template_ready(alias)
                if use_fast_db and not db_matches_migrations(conn):
                    raise RuntimeError(
                        f"Template test database {tmpl_name!r} does not match "
                        "current migrations after creation"
                    )
                conn.close()
            elif use_fast_db:
                # Template already matches migrations; ensure no leftover rows or
                # dead heap pages are cloned into new worker databases.
                conn.close()
                conn.settings_dict["NAME"] = tmpl_name
                conn.ensure_connection()
                fast_reset_db(alias)
                vacuum_bloated_tables(alias)
                conn.close()

        # Terminate lingering backends so CREATE DATABASE TEMPLATE succeeds cleanly.
        with admin_conn.cursor() as cur:
            cur.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname = %s AND pid <> pg_backend_pid()",
                (tmpl_name,),
            )
            quoted_template = _quote_ident(tmpl_name)
            for db_name in targets:
                quoted_target = _quote_ident(db_name)
                if db_name in existing:
                    cur.execute(
                        "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                        "WHERE datname = %s AND pid <> pg_backend_pid()",
                        (db_name,),
                    )
                    cur.execute(f"DROP DATABASE IF EXISTS {quoted_target}")
                try:
                    cur.execute(
                        f"CREATE DATABASE {quoted_target} TEMPLATE {quoted_template} "
                        "STRATEGY FILE_COPY"
                    )
                except Exception:
                    # PostgreSQL <15 does not accept STRATEGY FILE_COPY.
                    cur.execute(f"CREATE DATABASE {quoted_target} TEMPLATE {quoted_template}")
    finally:
        with contextlib.suppress(Exception):
            admin_conn.close()
        conn.close()
        conn.settings_dict["NAME"] = orig_name
        if had_cfg_test:
            if had_cfg_test_name:
                settings.DATABASES[alias]["TEST"]["NAME"] = orig_cfg_test_name
            else:
                settings.DATABASES[alias]["TEST"].pop("NAME", None)
        else:
            settings.DATABASES[alias].pop("TEST", None)
        if had_conn_test:
            if had_conn_test_name:
                conn.settings_dict["TEST"]["NAME"] = orig_conn_test_name
            else:
                conn.settings_dict["TEST"].pop("NAME", None)
        else:
            conn.settings_dict.pop("TEST", None)


@contextlib.contextmanager
def _unblock_django_db(pytest_config: Any = None):
    """Unblock pytest-django's database blocker when active.

    Supports both ``pytest-django`` >=4.11 (``config.stash[blocking_manager_key]``)
    and earlier releases (module-level ``_blocking_manager``).
    """
    try:
        from pytest_django import plugin as _pjd_plugin
    except ImportError:
        yield
        return

    manager = None
    blocking_key = getattr(_pjd_plugin, "blocking_manager_key", None)
    if pytest_config is not None and blocking_key is not None:
        manager = pytest_config.stash.get(blocking_key, None)
    if manager is None:
        manager = getattr(_pjd_plugin, "_blocking_manager", None)
    if manager is None:
        yield
        return

    with manager.unblock():
        yield
