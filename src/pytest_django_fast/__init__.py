"""Fast PostgreSQL resets, migration-fingerprinted --reuse-db, and pre-fork
parallel execution for pytest-django."""

from pytest_django_fast.db_clone import (
    drop_worker_databases,
    ensure_worker_databases,
    resolve_db_suffix,
    template_db_name,
    worker_db_name,
)
from pytest_django_fast.db_reset import (
    db_matches_migrations,
    drop_snapshot,
    ensure_snapshot,
    fast_reset_db,
    install_fast_db_patches,
    migration_fingerprint,
    vacuum_bloated_tables,
)
from pytest_django_fast.static_cache import install_static_cache, preload_static_dir

__version__ = "0.1.0a3"

__all__ = [
    "__version__",
    "db_matches_migrations",
    "drop_snapshot",
    "drop_worker_databases",
    "ensure_snapshot",
    "ensure_worker_databases",
    "fast_reset_db",
    "install_fast_db_patches",
    "install_static_cache",
    "migration_fingerprint",
    "preload_static_dir",
    "resolve_db_suffix",
    "template_db_name",
    "vacuum_bloated_tables",
    "worker_db_name",
]
