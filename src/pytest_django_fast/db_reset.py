"""Fast PostgreSQL database reset and migration-fingerprinted ``--reuse-db``.

Django's default ``TransactionTestCase`` teardown runs ``flush`` (truncating
every table in the schema) and, when ``serialized_rollback`` is used,
deserializes an entire JSON dump row-by-row to put migration-seeded reference
data back.

Instead, this module snapshots every non-empty table once into a
``_test_snapshot`` schema in PostgreSQL, and on teardown executes a single
PL/pgSQL block that:

1. Finds empty-by-default tables that actually allocated heap pages
   (``pg_relation_size(c.oid, 'main') > 0``) in a single catalog scan.
2. Checks only tables recorded in ``_test_snapshot._tables`` for row count or
   content differences against their snapshot.
3. Clears only those dirty tables using ``DELETE FROM`` under
   ``session_replication_role = 'replica'`` (avoiding cascading
   ``ACCESS EXCLUSIVE`` locks across dense foreign-key graphs; falling back to
   ``TRUNCATE ... CASCADE`` only for tables with ``ENABLE ALWAYS`` triggers).
4. Restores modified snapshot tables using
   ``INSERT INTO public.t SELECT * FROM _test_snapshot.t`` under
   ``session_replication_role = 'replica'``.

It also stores a content hash of all installed Django apps' migration files in
``_test_snapshot._meta_ready`` so ``--reuse-db`` workers skip Django's full
``MigrationGraph`` build when the database already matches the working tree.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

from django.db import connections

SNAPSHOT_SCHEMA = "_test_snapshot"
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_cached_fingerprint_key: tuple[str, ...] | None = None
_cached_fingerprint_val: str | None = None
_snapshot_ensured_dbs: set[tuple[str, str]] = set()
_configured_extra_schemas: tuple[str, ...] = ()
_configured_extra_paths: tuple[Path, ...] = ()
_configured_restart_identity: bool = False


_VACUUM_NON_SNAP_MIN_BYTES = 64 * 1024
_VACUUM_SNAP_MIN_BYTES = 64 * 1024
_VACUUM_SNAP_BLOAT_FACTOR = 4


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _validate_ident(name: str) -> str:
    if not _IDENT_RE.match(name):
        raise ValueError(f"Invalid PostgreSQL schema identifier: {name!r}")
    return name


def configure_db_reset(
    *,
    extra_schemas: Sequence[str] | None = None,
    extra_fingerprint_paths: Sequence[str | Path] | None = None,
    restart_identity: bool | None = None,
) -> None:
    """Configure PostgreSQL reset behavior for the current test session.

    Omitted (``None``) parameters leave previously configured values intact so
    internal idempotent setup calls do not overwrite session configuration.
    """
    global _configured_extra_schemas, _configured_extra_paths, _configured_restart_identity
    global _cached_fingerprint_key, _cached_fingerprint_val

    if extra_schemas is not None:
        _configured_extra_schemas = tuple(_validate_ident(s) for s in extra_schemas if s)
    if extra_fingerprint_paths is not None:
        _configured_extra_paths = tuple(Path(p).resolve() for p in extra_fingerprint_paths if p)
        _cached_fingerprint_key = None
        _cached_fingerprint_val = None
    if restart_identity is not None:
        _configured_restart_identity = bool(restart_identity)


def clear_caches() -> None:
    """Clear in-process fingerprint and snapshot caches (useful in tests)."""
    global _cached_fingerprint_key, _cached_fingerprint_val
    _cached_fingerprint_key = None
    _cached_fingerprint_val = None
    _snapshot_ensured_dbs.clear()


def _discover_migration_files() -> list[Path]:
    """Find migration ``.py`` files across all installed Django apps."""
    from django.apps import apps
    from django.db.migrations.loader import MigrationLoader

    paths: list[Path] = []
    seen_dirs: set[Path] = set()

    for app_config in sorted(apps.get_app_configs(), key=lambda c: c.label):
        module_name, explicit = MigrationLoader.migrations_module(app_config.label)
        if module_name is None:
            continue

        mig_dir: Path | None = None
        if not explicit:
            candidate = Path(app_config.path) / "migrations"
            if candidate.is_dir():
                mig_dir = candidate.resolve()
        else:
            try:
                spec = importlib.util.find_spec(module_name)
            except (ImportError, ModuleNotFoundError, ValueError):
                spec = None
            if spec and spec.submodule_search_locations:
                candidate = Path(next(iter(spec.submodule_search_locations)))
                if candidate.is_dir():
                    mig_dir = candidate.resolve()

        if mig_dir is None or mig_dir in seen_dirs:
            continue
        seen_dirs.add(mig_dir)
        paths.extend(sorted(p for p in mig_dir.glob("*.py") if p.is_file()))

    return paths


def migration_fingerprint(
    extra_paths: Iterable[str | Path] | None = None,
) -> str:
    """Content hash of all installed apps' migrations and DB-affecting settings.

    Cached in-process for the lifetime of the test run so repeated lookups cost
    microseconds.
    """
    global _cached_fingerprint_key, _cached_fingerprint_val
    from django.conf import settings

    resolved_extra = (
        tuple(Path(p).resolve() for p in extra_paths)
        if extra_paths is not None
        else _configured_extra_paths
    )
    mig_modules = getattr(settings, "MIGRATION_MODULES", {}) or {}
    installed = tuple(getattr(settings, "INSTALLED_APPS", ()))
    cache_key = (
        *installed,
        json.dumps(
            {k: str(v) for k, v in sorted(mig_modules.items())},
            sort_keys=True,
        ),
        *(str(p) for p in resolved_extra),
    )
    if _cached_fingerprint_key == cache_key and _cached_fingerprint_val is not None:
        return _cached_fingerprint_val

    h = hashlib.sha256()
    h.update(b"installed_apps\0")
    for app in installed:
        h.update(app.encode())
        h.update(b"\0")
    h.update(b"migration_modules\0")
    h.update(
        json.dumps(
            {k: str(v) for k, v in sorted(mig_modules.items())},
            sort_keys=True,
        ).encode()
    )
    h.update(b"\0")

    files: list[Path] = _discover_migration_files()
    for p in resolved_extra:
        if p.is_dir():
            files.extend(sorted(f for f in p.rglob("*.py") if f.is_file()))
        elif p.is_file():
            files.append(p)

    seen_files: set[Path] = set()
    for p in sorted(files):
        if p in seen_files:
            continue
        seen_files.add(p)
        h.update(str(p).encode())
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")

    digest = h.hexdigest()
    _cached_fingerprint_key = cache_key
    _cached_fingerprint_val = digest
    return digest


_ENSURE_SNAPSHOT_SQL = """
DO $$
DECLARE
    tbl text;
    has_rows boolean;
BEGIN
    IF to_regclass('_test_snapshot._meta_ready') IS NOT NULL THEN
        RETURN;
    END IF;

    CREATE SCHEMA IF NOT EXISTS _test_snapshot;
    CREATE TABLE IF NOT EXISTS _test_snapshot._tables (
        tbl text PRIMARY KEY
    );

    FOR tbl IN
        SELECT tablename
        FROM pg_tables
        WHERE schemaname = 'public'
          AND tablename <> 'django_migrations'
    LOOP
        EXECUTE format('SELECT EXISTS (SELECT 1 FROM public.%I)', tbl) INTO has_rows;
        IF has_rows THEN
            EXECUTE format('DROP TABLE IF EXISTS _test_snapshot.%I', tbl);
            EXECUTE format(
                'CREATE TABLE _test_snapshot.%I AS TABLE public.%I',
                tbl, tbl
            );
            INSERT INTO _test_snapshot._tables(tbl)
            VALUES (tbl)
            ON CONFLICT DO NOTHING;
        END IF;
    END LOOP;

    CREATE TABLE _test_snapshot._meta_ready (
        mig_hash text NOT NULL,
        created_at timestamptz DEFAULT now()
    );

    -- Truncate empty non-snapshot tables that allocated heap pages during
    -- migrations so pg_relation_size > 0 starts cleanly at 0 bytes.
    DECLARE
        empty_bloated text;
        old_role text;
    BEGIN
        SELECT string_agg(format('public.%I', c.relname), ', ')
        INTO empty_bloated
        FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        LEFT JOIN _test_snapshot._tables s ON s.tbl = c.relname
        WHERE n.nspname = 'public'
          AND c.relkind IN ('r', 'p')
          AND c.relname <> 'django_migrations'
          AND s.tbl IS NULL
          AND pg_relation_size(c.oid, 'main') > 0;
        IF empty_bloated IS NOT NULL THEN
            EXECUTE 'TRUNCATE TABLE ' || empty_bloated || ' CASCADE';
            -- Restore any snapshot table wiped by CASCADE from an empty parent table.
            old_role := current_setting('session_replication_role');
            PERFORM set_config('session_replication_role', 'replica', true);
            FOR tbl IN SELECT s.tbl FROM _test_snapshot._tables s
            LOOP
                EXECUTE format('SELECT EXISTS (SELECT 1 FROM public.%I)', tbl) INTO has_rows;
                IF NOT has_rows THEN
                    EXECUTE format(
                        'INSERT INTO public.%I SELECT * FROM _test_snapshot.%I',
                        tbl, tbl
                    );
                END IF;
            END LOOP;
            PERFORM set_config('session_replication_role', old_role, true);
        END IF;
    END;
END $$;
"""


def _build_fast_reset_sql(*, extra_schemas: Sequence[str], restart_identity: bool) -> str:
    extra_clause = ""
    if extra_schemas:
        quoted = ", ".join(f"'{_validate_ident(s)}'" for s in extra_schemas)
        extra_clause = f" OR n.nspname IN ({quoted})"
    identity_clause = " RESTART IDENTITY" if restart_identity else ""
    reset_non_snap_seqs = (
        """
            FOR seq_rec IN
                SELECT
                    pg_get_serial_sequence(format('%I.%I', rec.sch, rec.rel), a.attname) AS seq
                FROM pg_attribute a
                WHERE a.attrelid = rec.oid
                  AND a.attnum > 0
                  AND NOT a.attisdropped
            LOOP
                IF seq_rec.seq IS NOT NULL THEN
                    EXECUTE format('SELECT setval(%L, 1, false)', seq_rec.seq);
                END IF;
            END LOOP;"""
        if restart_identity
        else ""
    )

    return f"""
DO $$
DECLARE
    rec record;
    tbl text;
    trunc_dirty text[] := ARRAY[]::text[];
    has_rows boolean;
    snap_cnt bigint;
    pub_cnt bigint;
    differs boolean;
    trunc_list text;
    seq_rec record;
    old_role text;
BEGIN
    IF to_regclass('_test_snapshot._meta_ready') IS NULL THEN
        RETURN;
    END IF;

    old_role := current_setting('session_replication_role');
    PERFORM set_config('session_replication_role', 'replica', true);

    -- 1. Clear dirty non-snapshot tables (public tables not in snapshot +
    --    any configured extra schemas). Untouched tables stay at 0 bytes and
    --    are skipped in one catalog scan. For dirty tables we use DELETE under
    --    session_replication_role = 'replica' instead of TRUNCATE ... CASCADE:
    --    on schemas with dense cross-app foreign keys, TRUNCATE CASCADE locks
    --    and rewrites relfilenodes for the entire transitive FK closure (100+
    --    empty tables), whereas replica DELETE touches only the dirty tables.
    FOR rec IN
        SELECT
            c.oid AS oid,
            n.nspname AS sch,
            c.relname AS rel,
            EXISTS (
                SELECT 1
                FROM pg_trigger tg
                WHERE tg.tgrelid = c.oid
                  AND tg.tgenabled = 'A'
            ) AS has_always_trigger
        FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        LEFT JOIN _test_snapshot._tables s
          ON n.nspname = 'public' AND s.tbl = c.relname
        WHERE c.relkind = 'r'
          AND (
              (n.nspname = 'public' AND c.relname <> 'django_migrations' AND s.tbl IS NULL)
              {extra_clause}
          )
          AND pg_relation_size(c.oid, 'main') > 0
    LOOP
        EXECUTE format('SELECT EXISTS (SELECT 1 FROM %I.%I)', rec.sch, rec.rel) INTO has_rows;
        IF has_rows THEN
            IF rec.has_always_trigger THEN
                trunc_dirty := array_append(trunc_dirty, format('%I.%I', rec.sch, rec.rel));
            ELSE
                EXECUTE format('DELETE FROM %I.%I', rec.sch, rec.rel);
            END IF;
        END IF;{reset_non_snap_seqs}
    END LOOP;

    -- Fall back to TRUNCATE CASCADE only for dirty tables with ENABLE ALWAYS triggers.
    IF array_length(trunc_dirty, 1) IS NOT NULL THEN
        SELECT string_agg(x, ', ') INTO trunc_list FROM unnest(trunc_dirty) AS x;
        EXECUTE 'TRUNCATE TABLE ' || trunc_list || '{identity_clause} CASCADE';
    END IF;

    -- 2. Diff and restore snapshot tables (tables with migration-seeded rows).
    --    Cast rows to ::text so tables with json/point/etc. columns compare safely.
    FOR tbl IN
        SELECT s.tbl
        FROM _test_snapshot._tables s
        JOIN pg_tables t ON t.schemaname = 'public' AND t.tablename = s.tbl
    LOOP
        EXECUTE format('SELECT count(*) FROM public.%I', tbl) INTO pub_cnt;
        EXECUTE format('SELECT count(*) FROM _test_snapshot.%I', tbl) INTO snap_cnt;
        IF pub_cnt <> snap_cnt THEN
            differs := true;
        ELSE
            EXECUTE format(
                'SELECT EXISTS ('
                '  SELECT r::text FROM public.%I r'
                '  EXCEPT ALL'
                '  SELECT r::text FROM _test_snapshot.%I r'
                ')',
                tbl, tbl
            ) INTO differs;
        END IF;
        IF differs THEN
            EXECUTE format('DELETE FROM public.%I', tbl);
            EXECUTE format(
                'INSERT INTO public.%I SELECT * FROM _test_snapshot.%I',
                tbl, tbl
            );
            -- Advance owned sequences past restored snapshot rows so future
            -- inserts do not collide with restored primary keys.
            FOR seq_rec IN
                SELECT
                    a.attname AS col,
                    pg_get_serial_sequence(format('public.%I', tbl), a.attname) AS seq
                FROM pg_attribute a
                JOIN pg_class c ON c.oid = a.attrelid
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = 'public'
                  AND c.relname = tbl
                  AND a.attnum > 0
                  AND NOT a.attisdropped
            LOOP
                IF seq_rec.seq IS NOT NULL THEN
                    EXECUTE format(
                        'SELECT setval('
                        '%L, GREATEST(coalesce((SELECT max(%I) FROM public.%I), 1), 1), true'
                        ')',
                        seq_rec.seq, seq_rec.col, tbl
                    );
                END IF;
            END LOOP;
        END IF;
    END LOOP;

    PERFORM set_config('session_replication_role', old_role, true);
END $$;
"""


def ensure_snapshot(using: str = "default") -> None:
    """Snapshot migration-seeded reference tables once per PostgreSQL database."""
    conn = connections[using]
    if conn.vendor != "postgresql":
        return
    key = (using, str(conn.settings_dict["NAME"]))
    if key in _snapshot_ensured_dbs:
        return
    with conn.cursor() as cursor:
        cursor.execute(_ENSURE_SNAPSHOT_SQL)
        cursor.execute("SELECT 1 FROM _test_snapshot._meta_ready LIMIT 1")
        if cursor.fetchone() is None:
            cursor.execute(
                "INSERT INTO _test_snapshot._meta_ready (mig_hash) VALUES (%s)",
                [migration_fingerprint()],
            )
    _snapshot_ensured_dbs.add(key)


def db_matches_migrations(conn) -> bool:
    """Return True if ``conn`` already has a snapshot matching current migrations."""
    if conn.vendor != "postgresql":
        return False
    try:
        with conn.cursor() as cursor:
            cursor.execute("SELECT mig_hash FROM _test_snapshot._meta_ready LIMIT 1")
            row = cursor.fetchone()
            return row is not None and row[0] == migration_fingerprint()
    except Exception:
        return False


def drop_snapshot(conn) -> None:
    """Drop the ``_test_snapshot`` schema on ``conn``."""
    if conn.vendor != "postgresql":
        return
    _snapshot_ensured_dbs.discard((conn.alias, str(conn.settings_dict["NAME"])))
    with conn.cursor() as cursor:
        cursor.execute(f"DROP SCHEMA IF EXISTS {SNAPSHOT_SCHEMA} CASCADE")


def vacuum_bloated_tables(
    using: str = "default",
    *,
    extra_schemas: Sequence[str] | None = None,
    min_bytes: int = _VACUUM_NON_SNAP_MIN_BYTES,
) -> list[str]:
    """Reclaim dead heap pages on bloated PostgreSQL tables once per session.

    Because ``fast_reset_db`` clears dirty tables via ``DELETE FROM`` (avoiding
    ``TRUNCATE ... CASCADE`` lock cascades across dense FK graphs) and
    rolled-back savepoint tests also allocate pages, tables can accumulate dead
    tuples when ``autovacuum=off`` is paired with ``--reuse-db``.

    Running plain ``VACUUM`` outside a transaction shrinks empty bloated tables
    all the way back to 0 bytes (restoring the ``pg_relation_size > 0`` fast
    skip) and compacts bloated snapshot tables without acquiring FK cascade
    locks or wiping seeded rows. Returns the list of vacuumed ``schema.table``
    names.
    """
    conn = connections[using]
    if conn.vendor != "postgresql":
        return []
    if conn.in_atomic_block or not conn.get_autocommit():
        return []

    schemas = _configured_extra_schemas if extra_schemas is None else tuple(extra_schemas)
    extra_clause = ""
    if schemas:
        quoted = ", ".join(f"'{_validate_ident(s)}'" for s in schemas)
        extra_clause = f" OR n.nspname IN ({quoted})"

    snap_min = max(min_bytes, _VACUUM_SNAP_MIN_BYTES)
    bloated: list[tuple[str, str]] = []
    with conn.cursor() as cursor:
        cursor.execute("SELECT to_regclass('_test_snapshot._tables')")
        if cursor.fetchone()[0] is None:
            return []
        cursor.execute(
            f"""
            SELECT n.nspname, c.relname
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            LEFT JOIN _test_snapshot._tables s
              ON n.nspname = 'public' AND s.tbl = c.relname
            WHERE c.relkind = 'r'
              AND (
                  (n.nspname = 'public' AND c.relname <> 'django_migrations' AND s.tbl IS NULL)
                  {extra_clause}
              )
              AND pg_relation_size(c.oid, 'main') >= %s
            UNION ALL
            SELECT 'public'::name, c.relname
            FROM _test_snapshot._tables s
            JOIN pg_namespace n ON n.nspname = 'public'
            JOIN pg_class c ON c.relnamespace = n.oid AND c.relname = s.tbl AND c.relkind = 'r'
            JOIN pg_namespace sn ON sn.nspname = '_test_snapshot'
            JOIN pg_class sc
              ON sc.relnamespace = sn.oid AND sc.relname = s.tbl AND sc.relkind = 'r'
            WHERE pg_relation_size(c.oid, 'main') >= GREATEST(
                pg_relation_size(sc.oid, 'main') * %s,
                %s
            )
            """,
            [min_bytes, _VACUUM_SNAP_BLOAT_FACTOR, snap_min],
        )
        bloated = [(str(sch), str(rel)) for sch, rel in cursor.fetchall()]

    if not bloated:
        return []

    targets = ", ".join(f"{_quote_ident(sch)}.{_quote_ident(rel)}" for sch, rel in bloated)
    with conn.cursor() as cursor:
        cursor.execute(f"VACUUM {targets}")
    return [f"{sch}.{rel}" for sch, rel in bloated]


def fast_reset_db(
    using: str = "default",
    *,
    extra_schemas: Sequence[str] | None = None,
    restart_identity: bool | None = None,
) -> None:
    """Truncate only PostgreSQL tables modified since the snapshot and restore
    migration-seeded reference rows."""
    conn = connections[using]
    if conn.vendor != "postgresql":
        return
    schemas = _configured_extra_schemas if extra_schemas is None else tuple(extra_schemas)
    restart = _configured_restart_identity if restart_identity is None else bool(restart_identity)
    ensure_snapshot(using)
    sql = _build_fast_reset_sql(extra_schemas=schemas, restart_identity=restart)
    with conn.cursor() as cursor:
        cursor.execute(sql)
    try:
        from django.contrib.contenttypes.models import ContentType

        ContentType.objects.clear_cache()
    except Exception:
        pass


def install_fast_db_patches(
    *,
    patch_keepdb: bool = True,
    patch_transactional_teardown: bool = True,
    extra_schemas: Sequence[str] | None = None,
    extra_fingerprint_paths: Sequence[str | Path] | None = None,
    restart_identity: bool | None = None,
) -> None:
    """Install fast ``--reuse-db`` and ``TransactionTestCase`` teardown patches.

    Safe to call multiple times (idempotent). Omitted (``None``) configuration
    arguments preserve existing session settings. Non-PostgreSQL databases are
    left untouched and fall through to Django's built-in implementations.
    """
    configure_db_reset(
        extra_schemas=extra_schemas,
        extra_fingerprint_paths=extra_fingerprint_paths,
        restart_identity=restart_identity,
    )

    if patch_keepdb:
        _install_keepdb_patch()
    if patch_transactional_teardown:
        _install_transactional_teardown_patch()


def _install_keepdb_patch() -> None:
    from django.db.backends.base.creation import BaseDatabaseCreation

    if getattr(BaseDatabaseCreation, "_pdfast_keepdb_patched", False):
        return

    original_create_test_db = BaseDatabaseCreation.create_test_db
    original_serialize = BaseDatabaseCreation.serialize_db_to_string

    def fast_create_test_db(self, *args, **kwargs):
        verbosity = kwargs.get("verbosity", args[0] if len(args) >= 1 else 1)
        has_serialize = "serialize" in kwargs or len(args) >= 3
        serialize = kwargs.get("serialize", args[2] if len(args) >= 3 else None)
        keepdb = bool(kwargs.get("keepdb", args[3] if len(args) >= 4 else False))

        matched = False
        needs_recreate = False
        if keepdb and self.connection.vendor == "postgresql":
            test_database_name = self._get_test_db_name()
            orig_name = self.connection.settings_dict["NAME"]
            try:
                self.connection.close()
                self.connection.settings_dict["NAME"] = test_database_name
                self.connection.ensure_connection()
                if db_matches_migrations(self.connection):
                    fast_reset_db(self.connection.alias)
                    vacuum_bloated_tables(self.connection.alias)
                    matched = True
                    return test_database_name
                # The test DB exists but its fingerprint does not match the
                # current working tree (or it has no snapshot). Drop and
                # rebuild from scratch rather than migrating in place so
                # switching back from a branch with extra migrations never
                # stamps a stale schema as current and leftover rows from an
                # interrupted run never get baked into _test_snapshot.
                needs_recreate = True
            except Exception:
                # Database does not exist yet (or failed to connect/reset);
                # let Django create or recreate it cleanly below.
                pass
            finally:
                if not matched:
                    self.connection.close()
                    self.connection.settings_dict["NAME"] = orig_name

        if needs_recreate:
            recreate_kwargs: dict[str, object] = {
                "verbosity": verbosity,
                "autoclobber": True,
                "keepdb": False,
            }
            if has_serialize:
                recreate_kwargs["serialize"] = serialize
            result = original_create_test_db(self, **recreate_kwargs)
        else:
            result = original_create_test_db(self, *args, **kwargs)
        if self.connection.vendor == "postgresql":
            # Invalidate any cached snapshot marker when Django recreated or
            # migrated the database from scratch.
            _snapshot_ensured_dbs.discard((self.connection.alias, str(result)))
            ensure_snapshot(self.connection.alias)
        return result

    def fast_serialize_db_to_string(self):
        if self.connection.vendor == "postgresql":
            return "[]"
        return original_serialize(self)

    BaseDatabaseCreation.create_test_db = fast_create_test_db
    BaseDatabaseCreation.serialize_db_to_string = fast_serialize_db_to_string
    BaseDatabaseCreation._pdfast_keepdb_patched = True


def _install_transactional_teardown_patch() -> None:
    from django.test import TransactionTestCase

    if getattr(TransactionTestCase, "_pdfast_teardown_patched", False):
        return

    original_fixture_teardown = TransactionTestCase._fixture_teardown

    def fast_fixture_teardown(self):
        # Respect Django's own available_apps isolation tests; use fast PG reset
        # for normal transactional / live_server tests on PostgreSQL.
        if self.available_apps is not None:
            return original_fixture_teardown(self)

        db_names = list(self._databases_names(include_mirrors=False))
        if not db_names or not all(
            connections[alias].vendor == "postgresql" for alias in db_names
        ):
            return original_fixture_teardown(self)

        for alias in db_names:
            fast_reset_db(
                alias,
                restart_identity=(True if self.reset_sequences else _configured_restart_identity),
            )
            connections[alias].close()
        return None

    TransactionTestCase._fixture_teardown = fast_fixture_teardown
    TransactionTestCase._pdfast_teardown_patched = True
