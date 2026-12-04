"""Real PostgreSQL integration tests for snapshot reset, migration fingerprinting,
--reuse-db patch, and FILE_COPY worker DB cloning."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from pytest_django_fast.db_clone import (
    _open_db_connection,
    _open_maintenance_connection,
    drop_worker_databases,
    ensure_worker_databases,
    template_db_name,
    worker_db_name,
)
from pytest_django_fast.db_reset import (
    clear_caches,
    configure_db_reset,
    db_matches_migrations,
    drop_snapshot,
    ensure_snapshot,
    fast_reset_db,
    install_fast_db_patches,
    migration_fingerprint,
    vacuum_bloated_tables,
)

pytestmark = pytest.mark.skipif(
    not os.environ.get("PGHOST"),
    reason="PostgreSQL integration tests require PGHOST to be set",
)


@pytest.fixture(scope="module")
def pg_django():
    os.environ["DJANGO_SETTINGS_MODULE"] = "tests.sample_project.settings"
    import django

    django.setup()
    from django.db import connection

    clear_caches()
    install_fast_db_patches(patch_keepdb=True, patch_transactional_teardown=True)

    # Freshly create the template test database for this module.
    old_name = connection.settings_dict["NAME"]
    test_db_name = connection.creation.create_test_db(verbosity=0, autoclobber=True, keepdb=False)
    try:
        yield connection, test_db_name
    finally:
        connection.close()
        # Clean up test DB and any cloned worker DBs.
        admin = _open_maintenance_connection(connection)
        try:
            with admin.cursor() as cur:
                for db in [test_db_name, *(f"{test_db_name}_gw{i}" for i in range(4))]:
                    cur.execute(
                        "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                        "WHERE datname = %s AND pid <> pg_backend_pid()",
                        (db,),
                    )
                    cur.execute(f'DROP DATABASE IF EXISTS "{db}"')
        finally:
            admin.close()
        connection.settings_dict["NAME"] = old_name
        clear_caches()


def test_migration_fingerprint_detects_extra_path_edits(pg_django, tmp_path: Path):
    extra = tmp_path / "extra_setting.py"
    extra.write_text("A = 1\n")

    clear_caches()
    fp1 = migration_fingerprint(extra_paths=[extra])
    fp2 = migration_fingerprint(extra_paths=[extra])
    assert fp1 == fp2

    extra.write_text("A = 2\n")
    clear_caches()
    fp3 = migration_fingerprint(extra_paths=[extra])
    assert fp3 != fp1


def test_snapshot_and_fast_reset_restore_seeded_rows_and_clear_dirty_tables(pg_django):
    connection, _ = pg_django
    from tests.sample_project.demo.models import Category, Item

    ensure_snapshot("default")
    assert db_matches_migrations(connection)
    assert list(Category.objects.values_list("code", flat=True)) == ["HYD", "ENG"]

    # Mutate both empty table (Item) and migration-seeded table (Category).
    hyd = Category.objects.get(code="HYD")
    Item.objects.create(category=hyd, title="Pump", qty=5)
    hyd.name = "Tampered"
    hyd.meta = {"seeded": False}
    hyd.save()
    Category.objects.create(code="TMP", name="Temporary")

    fast_reset_db("default", restart_identity=True)

    # Dirty empty table cleared and its sequence reset back to 1; seeded rows restored.
    assert Item.objects.count() == 0
    assert list(Category.objects.values_list("code", "name", "meta")) == [
        ("HYD", "Hydraulics", {"seeded": True}),
        ("ENG", "Engine", {"seeded": True}),
    ]
    recreated = Item.objects.create(category=Category.objects.get(code="HYD"), title="AfterReset")
    assert recreated.pk == 1
    # Sequence was advanced past restored rows so a new insert never collides.
    extra = Category.objects.create(code="NEW", name="New Cat")
    assert extra.pk > 2
    fast_reset_db("default")
    assert Item.objects.count() == 0
    assert list(Category.objects.values_list("code", flat=True)) == ["HYD", "ENG"]


def test_fast_reset_truncates_configured_extra_schemas(pg_django):
    connection, _ = pg_django
    with connection.cursor() as cur:
        cur.execute("CREATE SCHEMA IF NOT EXISTS _aux_test")
        cur.execute("CREATE TABLE IF NOT EXISTS _aux_test.scratch (val text)")
        cur.execute("INSERT INTO _aux_test.scratch (val) VALUES ('dirty')")

    configure_db_reset(extra_schemas=["_aux_test"])
    try:
        fast_reset_db("default")
        with connection.cursor() as cur:
            cur.execute("SELECT count(*) FROM _aux_test.scratch")
            assert cur.fetchone()[0] == 0
    finally:
        configure_db_reset(extra_schemas=[])
        with connection.cursor() as cur:
            cur.execute("DROP SCHEMA IF EXISTS _aux_test CASCADE")


def test_keepdb_patch_drops_and_rebuilds_on_mismatch_without_baking_stale_schema_or_dirty_rows(
    pg_django,
):
    connection, test_db_name = pg_django
    from tests.sample_project.demo.models import Category, Item

    # Dirty the DB, then invoke keepdb=True: fingerprint match should fast-reset
    # and return without invoking migrate.
    Item.objects.create(category=Category.objects.first(), title="Stale", qty=1)
    assert db_matches_migrations(connection)

    orig_name = connection.settings_dict["NAME"]
    # Temporarily restore logical base name as Django expects before create_test_db.
    connection.settings_dict["NAME"] = os.environ.get("PGDATABASE", "postgres")
    try:
        returned = connection.creation.create_test_db(verbosity=0, keepdb=True)
        assert returned == test_db_name
        assert Item.objects.count() == 0
        assert Category.objects.count() == 2

        # Simulate:
        # 1. A branch with an extra migration added an extra table + column.
        # 2. A killed test left dirty rows in public.demo_item and tampered
        #    with seeded Category rows.
        # 3. User switched back to a branch with a different fingerprint.
        Item.objects.create(category=Category.objects.first(), title="LeftoverFromCrash", qty=9)
        Category.objects.filter(code="HYD").update(name="Corrupted")
        with connection.cursor() as cur:
            cur.execute("CREATE TABLE public._stale_branch_table (id int)")
            cur.execute("ALTER TABLE public.demo_item ADD COLUMN _stale_col text")
            cur.execute("UPDATE _test_snapshot._meta_ready SET mig_hash = 'stale'")
        assert not db_matches_migrations(connection)

        connection.settings_dict["NAME"] = os.environ.get("PGDATABASE", "postgres")
        connection.creation.create_test_db(verbosity=0, keepdb=True)
        assert db_matches_migrations(connection)

        # DB must have been dropped and rebuilt cleanly: stale branch schema is
        # gone, leftover rows were NOT baked into _test_snapshot, and seeded
        # rows are intact.
        assert Item.objects.count() == 0
        assert list(Category.objects.values_list("code", "name")) == [
            ("HYD", "Hydraulics"),
            ("ENG", "Engine"),
        ]
        with connection.cursor() as cur:
            cur.execute("SELECT to_regclass('public._stale_branch_table')")
            assert cur.fetchone()[0] is None
            cur.execute(
                "SELECT 1 FROM information_schema.columns "
                "WHERE table_name = 'demo_item' AND column_name = '_stale_col'"
            )
            assert cur.fetchone() is None
            cur.execute("SELECT tbl FROM _test_snapshot._tables WHERE tbl = 'demo_item'")
            assert cur.fetchone() is None
    finally:
        connection.settings_dict["NAME"] = orig_name


def test_keepdb_vacuums_bloated_tables_back_to_zero_bytes(pg_django):
    connection, _ = pg_django
    from django.db import transaction

    from tests.sample_project.demo.models import Category, Item

    hyd = Category.objects.get(code="HYD")
    # Bloat demo_item past the 64 KB session vacuum threshold via both DELETE
    # and rolled-back INSERTs (which autovacuum=off never shrinks).
    Item.objects.bulk_create(
        [Item(category=hyd, title=f"del-{i:05d}", qty=i) for i in range(1500)]
    )
    fast_reset_db("default")
    try:
        with transaction.atomic():
            Item.objects.bulk_create(
                [Item(category=hyd, title=f"rb-{i:05d}", qty=i) for i in range(1500)]
            )
            raise RuntimeError("force rollback")
    except RuntimeError:
        pass

    with connection.cursor() as cur:
        cur.execute("SELECT pg_relation_size('public.demo_item', 'main')")
        size_before = cur.fetchone()[0]
    assert size_before >= 64 * 1024

    orig_name = connection.settings_dict["NAME"]
    connection.settings_dict["NAME"] = os.environ.get("PGDATABASE", "postgres")
    try:
        connection.creation.create_test_db(verbosity=0, keepdb=True)
    finally:
        connection.settings_dict["NAME"] = orig_name

    with connection.cursor() as cur:
        cur.execute("SELECT pg_relation_size('public.demo_item', 'main')")
        size_after = cur.fetchone()[0]
    assert size_after == 0
    assert vacuum_bloated_tables("default") == []


def test_ensure_worker_databases_checks_fingerprints_and_supports_db_suffix_isolation(pg_django):
    connection, test_db_name = pg_django
    hook_calls: list[str] = []

    def on_ready(alias: str) -> None:
        hook_calls.append(alias)
        with connection.cursor() as cur:
            cur.execute("CREATE SCHEMA IF NOT EXISTS _cloned_marker")
            cur.execute("CREATE TABLE IF NOT EXISTS _cloned_marker.ok (n int)")

    orig_name = connection.settings_dict["NAME"]
    connection.settings_dict["NAME"] = os.environ.get("PGDATABASE", "postgres")
    try:
        ensure_worker_databases(3, create_db=True, on_template_ready=on_ready)
        assert hook_calls == ["default"]

        # Verify all 3 worker DBs exist and inherited both _test_snapshot and _cloned_marker.
        admin = _open_maintenance_connection(connection)
        try:
            with admin.cursor() as cur:
                cur.execute(
                    "SELECT datname FROM pg_database WHERE datname = ANY(%s)",
                    ([f"{test_db_name}_gw{i}" for i in range(3)],),
                )
                found = {row[0] for row in cur.fetchall()}
                assert found == {f"{test_db_name}_gw{i}" for i in range(3)}
        finally:
            admin.close()

        # Re-running with create_db=False when all worker DBs match is a fast no-op.
        hook_calls.clear()
        ensure_worker_databases(3, create_db=False, on_template_ready=on_ready)
        assert hook_calls == []

        # Corrupt a single worker's fingerprint + add a stale table: prefork DB
        # setup must detect the stale worker and re-clone it cleanly.
        gw1 = f"{test_db_name}_gw1"
        raw_gw1 = _open_db_connection(connection, gw1)
        try:
            with raw_gw1.cursor() as cur:
                cur.execute("CREATE TABLE public._stale_worker_tbl (id int)")
                cur.execute("UPDATE _test_snapshot._meta_ready SET mig_hash = 'stale_worker'")
        finally:
            raw_gw1.close()

        hook_calls.clear()
        ensure_worker_databases(3, create_db=False, on_template_ready=on_ready)
        # Template still matched so only gw1 was re-cloned without rebuilding template.
        assert hook_calls == []
        raw_gw1 = _open_db_connection(connection, gw1)
        try:
            with raw_gw1.cursor() as cur:
                cur.execute("SELECT to_regclass('public._stale_worker_tbl')")
                assert cur.fetchone()[0] is None
                cur.execute("SELECT mig_hash FROM _test_snapshot._meta_ready LIMIT 1")
                assert cur.fetchone()[0] == migration_fingerprint()
        finally:
            raw_gw1.close()

        # Corrupt BOTH template and worker fingerprints: must drop & rebuild
        # template (running on_template_ready) and re-clone all workers.
        for stale_db in [test_db_name, *(f"{test_db_name}_gw{i}" for i in range(3))]:
            raw_c = _open_db_connection(connection, stale_db)
            try:
                with raw_c.cursor() as cur:
                    cur.execute("UPDATE _test_snapshot._meta_ready SET mig_hash = 'stale_all'")
            finally:
                raw_c.close()

        hook_calls.clear()
        ensure_worker_databases(3, create_db=False, on_template_ready=on_ready)
        assert hook_calls == ["default"]

        # DB suffix isolation: two parallel agents with distinct suffixes never
        # collide or drop each other's databases on create_db=True.
        ensure_worker_databases(2, create_db=True, db_suffix="agent_a")
        ensure_worker_databases(2, create_db=True, db_suffix="agent_b")
        db_a0 = worker_db_name("default", 0, db_suffix="agent_a", n_workers=2)
        db_b0 = worker_db_name("default", 0, db_suffix="agent_b", n_workers=2)
        tmpl_a = template_db_name("default", db_suffix="agent_a", n_workers=2)
        assert db_a0 != db_b0

        admin = _open_maintenance_connection(connection)
        try:
            with admin.cursor() as cur:
                cur.execute(
                    "SELECT datname FROM pg_database WHERE datname = ANY(%s)",
                    ([tmpl_a, db_a0, db_b0],),
                )
                assert {row[0] for row in cur.fetchall()} == {tmpl_a, db_a0, db_b0}
        finally:
            admin.close()

        drop_worker_databases(2, db_suffix="agent_a", include_template=True)
        drop_worker_databases(2, db_suffix="agent_b", include_template=True)
    finally:
        connection.settings_dict["NAME"] = orig_name
        drop_snapshot(connection)
        ensure_snapshot("default")
