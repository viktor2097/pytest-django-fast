"""Automatic PostgreSQL worker database cloning using ``STRATEGY FILE_COPY``.

PostgreSQL 15+ defaults ``CREATE DATABASE ... TEMPLATE`` to ``STRATEGY WAL_LOG``,
which streams every page through WAL and is ~5-7x slower than ``FILE_COPY`` on
ephemeral / tmpfs test databases. This module ensures every pre-fork worker
database ``<base_test_db>_gw0..gw{N-1}`` exists before ``os.fork()`` by cloning
the migrated, snapshotted template database with ``FILE_COPY`` (falling back to
the default strategy on PostgreSQL <15).

Works with both ``psycopg`` (v3) and ``psycopg2`` without requiring either as an
explicit package dependency.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence
from typing import Any

from django.db import connections

from pytest_django_fast.db_reset import (
    db_matches_migrations,
    ensure_snapshot,
    install_fast_db_patches,
)


def _open_maintenance_connection(conn) -> Any:
    """Open an autocommit connection to the PostgreSQL ``postgres`` maintenance DB."""
    params = dict(conn.get_connection_params())
    params["dbname"] = "postgres"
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


def _quote_ident(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _base_test_db_name(alias: str) -> str:
    from django.conf import settings

    db_cfg = settings.DATABASES[alias]
    test_name = (db_cfg.get("TEST") or {}).get("NAME")
    if test_name:
        return str(test_name)
    return f"test_{db_cfg['NAME']}"


def ensure_worker_databases(
    n_workers: int,
    *,
    create_db: bool = False,
    aliases: Sequence[str] | None = None,
    on_template_ready: Callable[[str], None] | None = None,
    pytest_config: Any = None,
) -> None:
    """Ensure ``<test_db>_gw0..gw{n_workers - 1}`` exist for PostgreSQL aliases.

    If all worker databases already exist and ``create_db`` is False (for example
    when CI pre-cloned them), this runs a single metadata query (~1ms) and
    returns immediately. Otherwise it ensures the template test database is
    migrated and snapshotted, invokes ``on_template_ready(alias)`` if given, and
    clones any missing (or all, when ``create_db=True``) worker databases.
    """
    from django.conf import settings

    install_fast_db_patches(patch_keepdb=True, patch_transactional_teardown=False)

    target_aliases = (
        list(aliases)
        if aliases is not None
        else [
            alias
            for alias, cfg in settings.DATABASES.items()
            if not (cfg.get("TEST") or {}).get("MIRROR")
            and connections[alias].vendor == "postgresql"
        ]
    )

    for alias in target_aliases:
        conn = connections[alias]
        if conn.vendor != "postgresql":
            continue
        _ensure_alias_worker_dbs(
            alias,
            conn,
            n_workers=n_workers,
            create_db=create_db,
            on_template_ready=on_template_ready,
            pytest_config=pytest_config,
        )


def _ensure_alias_worker_dbs(
    alias: str,
    conn,
    *,
    n_workers: int,
    create_db: bool,
    on_template_ready: Callable[[str], None] | None,
    pytest_config: Any = None,
) -> None:
    from django.conf import settings

    orig_name = settings.DATABASES[alias]["NAME"]
    base_test_name = _base_test_db_name(alias)
    wanted = [f"{base_test_name}_gw{i}" for i in range(n_workers)]

    admin_conn = _open_maintenance_connection(conn)
    try:
        with admin_conn.cursor() as cur:
            cur.execute(
                "SELECT datname FROM pg_database WHERE datname = ANY(%s)",
                ([base_test_name, *wanted],),
            )
            existing = {row[0] for row in cur.fetchall()}

        missing = [name for name in wanted if name not in existing]
        if not missing and not create_db:
            return

        # Make sure the template test DB is migrated and snapshotted.
        with _unblock_django_db(pytest_config):
            conn.close()
            conn.creation.create_test_db(verbosity=0, autoclobber=True, keepdb=not create_db)
            ensure_snapshot(alias)
            if on_template_ready is not None:
                on_template_ready(alias)
            if not db_matches_migrations(conn):
                raise RuntimeError(
                    f"Template test database {base_test_name!r} does not match "
                    "current migrations after creation"
                )
            conn.close()

        # Terminate lingering backends so CREATE DATABASE TEMPLATE succeeds cleanly.
        with admin_conn.cursor() as cur:
            cur.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname = %s AND pid <> pg_backend_pid()",
                (base_test_name,),
            )
            targets = wanted if create_db else missing
            quoted_template = _quote_ident(base_test_name)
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
