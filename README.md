# pytest-django-fast

Drop-in `pytest-django` companion plugin that makes large Django + PostgreSQL test suites significantly faster without weakening test isolation or skipping real database queries.

## What it speeds up

1. **Pre-fork parallel runner with post-fork parallel collection (`--fast-prefork=auto`)**
   - `pytest-xdist` spawns `N` fresh Python processes that each run `django.setup()`, import every app, and parse/collect the entire suite.
   - `pytest-django-fast` runs `django.setup()` and shared URL/module prewarming **once** in the parent, freezes the heap with `gc.freeze()` for Linux Copy-on-Write memory sharing, and `os.fork()`s `N` workers that steal and collect individual test files in parallel via `session.perform_collect()`.
   - Large pure-function files (`>= 80 KB` by default) automatically shard 4 ways so one big test file never pins a worker tail; files with module/class fixtures stay together automatically.
   - Between chunks, workers tear down to `session` scope (`nextitem=session`) so `monkeypatch`, DB rollbacks, and module/class fixtures reset *before* importing the next file while keeping `django_db_setup` alive.
   - Workers stream serialized pytest `TestReport` / `CollectReport` events back to the parent in real time, preserving `--junitxml`, `--lf`/`--ff`, `-r`, `--durations`, `pytest-cov` / `coverage.py` data merging, live progress output, and fail-fast worker crash detection (a worker killed by OOM/`SIGKILL`, `SIGSEGV`, or premature exit always fails the run and reports the active test).

2. **PostgreSQL `_test_snapshot` dirty-table reset (automatic on PostgreSQL)**
   - Django's `TransactionTestCase` / `transactional_db` / `live_server` teardown runs `flush` across every table and (when `serialized_rollback` is used) deserializes JSON row-by-row.
   - `pytest-django-fast` snapshots migration-seeded reference tables once into a `_test_snapshot` schema, scans `pg_relation_size(c.oid, 'main') > 0` to skip untouched empty tables in one catalog query, clears only dirty tables with `DELETE FROM` under `session_replication_role = 'replica'` (avoiding `TRUNCATE ... CASCADE` locking and relfilenode churn across dense foreign-key graphs; falling back to `TRUNCATE ... CASCADE` only for tables with `ENABLE ALWAYS` triggers), and restores modified snapshot rows while advancing owned sequences.
   - At the start of each `--reuse-db` session, bloated empty or snapshot tables are compacted with plain `VACUUM` (shrinking dead heap pages from `DELETE` and rolled-back savepoints back to 0 bytes without FK cascade locks).

3. **Migration-fingerprinted `--reuse-db` skip (automatic on PostgreSQL)**
   - Hashes all installed Django apps' migration files once and stores the digest in `_test_snapshot._meta_ready`.
   - `--reuse-db` workers whose database already matches the fingerprint skip Django's `MigrationGraph` build and jump straight to a clean fast reset (~30–40ms instead of ~2s per worker).
   - On a fingerprint mismatch (switching branches forward/backward, editing a migration, or un-snapshotted state), the database is dropped and rebuilt cleanly rather than migrated in place, so stale branch schemas are never stamped as current and leftover rows from an interrupted run are never baked into `_test_snapshot`.

4. **Automatic `STRATEGY FILE_COPY` worker DB cloning & DB isolation**
   - Under `--fast-prefork`, missing or stale `<test_db>_gw0..gw{N-1}` databases are automatically verified against the migration fingerprint and cloned from the migrated, snapshotted template database using PostgreSQL 15+'s fast `STRATEGY FILE_COPY` (falling back cleanly on older PostgreSQL). Works with both `psycopg` (v3) and `psycopg2`.
   - Pass `--fast-db-suffix=auto` (per-worktree hash), `--fast-db-suffix=ephemeral` (per-PID with automatic cleanup on exit), or `--fast-db-suffix=<name>` (or `PYTEST_DJANGO_FAST_DB_SUFFIX` / `fast_db_suffix`) to isolate parallel agents or concurrent runs sharing one PostgreSQL server.

5. **Optional in-memory static asset cache (`install_static_cache`)**
   - Preloads built static bundles once before `os.fork()` so `live_server` / browser E2E workers serve content-hashed JS/CSS from CoW memory with immutable `Cache-Control` headers instead of running `staticfiles.finders` disk scans per request.

## Benchmarks

Measured on PostgreSQL 17 (tmpfs), Python 3.14, Django 6.1, 8 parallel workers using the reproducible generator and runner in `benchmarks/`:

```sh
python benchmarks/gen_project.py benchmarks/demo_project --apps 8 --models 15 --rounds 24 --cases 100
python benchmarks/bench.py benchmarks/demo_project --workers 8
```

Generated project: **8 apps, 120 interconnected models, 192 migrations (including `RunPython` data migrations), 48 test files, 6,200 parametrized tests** (~77% savepoint `django_db` ORM/view tests, ~10% `transactional_db` / `TransactionTestCase`, ~13% non-DB unit tests). Every scenario runs and passes all 6,200 tests.

### Cold run (`--create-db`, fresh PostgreSQL database — CI scenario)

| Scenario | Tests | Time | Speedup |
| --- | ---: | ---: | ---: |
| Stock `pytest` (1w) | 6,200 | 59.12s | 1.00× |
| Stock `pytest` + [`django-fastmig`](https://github.com/viktor2097/django-fastmig) (1w) | 6,200 | 52.15s | 1.13× |
| `pytest-xdist` (`-n 8`) | 6,200 | 34.38s | 1.72× |
| `pytest-xdist` (`-n 8`) + `django-fastmig` | 6,200 | 21.10s | 2.80× |
| `pytest-django-fast` (1w, fast reset only) | 6,200 | 22.94s | 2.58× |
| `pytest-xdist` (`-n 8`) + `pytest-django-fast` | 6,200 | 22.80s | 2.59× |
| `pytest-django-fast` (`--fast-prefork=8`) | 6,200 | 13.91s | 4.25× |
| **`pytest-django-fast` (`--fast-prefork=8`) + `django-fastmig`** | **6,200** | **4.89s** | **12.08×** |

### Warm run (`--reuse-db`, local dev loop)

| Scenario | Tests | Time | Speedup |
| --- | ---: | ---: | ---: |
| Stock `pytest --reuse-db` (1w) | 6,200 | 50.79s | 1.00× |
| `pytest-xdist --reuse-db` (`-n 8`) | 6,200 | 17.72s | 2.87× |
| `pytest-django-fast --reuse-db` (1w, fast reset only) | 6,200 | 12.22s | 4.16× |
| `pytest-xdist --reuse-db` (`-n 8`) + `pytest-django-fast` | 6,200 | 4.34s | 11.70× |
| **`pytest-django-fast --reuse-db` (`--fast-prefork=8`)** | **6,200** | **2.29s** | **22.13×** |

### Targeted single file (`--reuse-db`, 50 `transactional_db` tests)

| Scenario | Tests | Time | Speedup |
| --- | ---: | ---: | ---: |
| Stock `pytest --reuse-db` | 50 | 4.40s | 1.00× |
| **`pytest-django-fast --reuse-db`** | **50** | **0.90s** | **4.89×** |

Note: the 22× warm figure reflects a suite where ~10% of tests are transactional with lightweight test bodies (so stock `flush` + per-worker boot dominate). In CPU-heavy suites with mostly savepoint tests, expect the startup/collection savings (`4.34s → 2.29s` over `xdist + fast reset`) plus faster transactional resets rather than an order-of-magnitude total drop.

Pairing with [`django-fastmig`](https://github.com/viktor2097/django-fastmig) is strongly recommended for cold/CI runs: `django-fastmig` accelerates initial template migration (`13.91s → 4.89s`), while `pytest-django-fast` handles single-pass migration + `FILE_COPY` cloning, CoW pre-fork + parallel collection, replica-`DELETE` dirty-table resets, and zero-migrate `--reuse-db` warm runs.

## Installation

```sh
pip install pytest-django-fast
```

For fast cold/CI database creation on projects with many migrations, pair with [`django-fastmig`](https://github.com/viktor2097/django-fastmig):

```sh
pip install pytest-django-fast django-fastmig
```

```python
# settings.py
INSTALLED_APPS = ["fastmig", *INSTALLED_APPS]
```

Requires Python 3.10+, Django 4.2+, pytest 8+, and `pytest-django` 4.8+.

## Quick start

PostgreSQL fast reset and `--reuse-db` fingerprinting activate automatically when `pytest-django-fast` is installed (and no-op cleanly on SQLite/MySQL).

Run your suite with pre-fork parallelism:

```sh
pytest --fast-prefork=auto
```

Or pass an explicit worker count / profile breakdown:

```sh
pytest --fast-prefork=8 --fast-profile
pytest --fast-prefork=auto --create-db             # rebuild template DB and re-clone workers
pytest --fast-prefork=auto --fast-db-suffix=auto   # isolate worker DBs per worktree/checkout
pytest --no-fast-db                                # disable PostgreSQL snapshot/keepdb patches
```

For browser E2E or parametrized suites that should split at item granularity instead of file granularity:

```sh
pytest --fast-prefork=auto -m e2e
```

## Configuration (`pytest.ini` / `pyproject.toml`)

| Option | Default | Purpose |
| --- | --- | --- |
| `fast_db` | `true` | Enable PostgreSQL `_test_snapshot` reset and `--reuse-db` fingerprinting. |
| `fast_db_suffix` | `""` | Isolate PostgreSQL test/worker DB names (`"auto"` hashes rootdir per worktree, `"ephemeral"` uses PID and drops DBs on exit, or a custom name; also via `--fast-db-suffix` / `PYTEST_DJANGO_FAST_DB_SUFFIX`). |
| `fast_extra_schemas` | `[]` | Extra PostgreSQL schemas whose dirty tables are cleared on reset (e.g. fake external DB schemas). |
| `fast_fingerprint_paths` | `[]` | Extra files/directories (relative to rootdir) included in the `--reuse-db` migration hash. |
| `fast_restart_identity` | `false` | Reset PostgreSQL sequences on dirty-table cleanup (also enabled per test when `reset_sequences = True` or `--fast-restart-identity`). |
| `fast_prewarm_modules` | `[]` | Dotted Python module paths imported once in the parent before `os.fork()` (in addition to `settings.ROOT_URLCONF`). |
| `fast_priority_patterns` | `["migration"]` | Path/nodeid substrings scheduled first so the slowest tests start at `t=0`. |
| `fast_item_level_paths` | `[]` | Paths (relative to rootdir) that always use upfront item-level chunking instead of file-level collection. |
| `fast_item_level_markers` | `["e2e"]` | Markers that switch to item-level chunking when selected via `-m`. |
| `fast_single_item_markers` | `["e2e"]` | Markers whose tests default to chunk size `1` under `--fast-prefork`. |
| `fast_shard_min_kb` | `80` | Minimum file size (KB) for 4-way sharding of pure-function test files (`0` disables). |

Example `pyproject.toml`:

```toml
[tool.pytest.ini_options]
DJANGO_SETTINGS_MODULE = "myproject.settings.test"
fast_prewarm_modules = ["myproject.testing"]
fast_priority_patterns = ["migration", "test_slow_module"]
fast_item_level_paths = ["myproject/e2e"]
```

## Extension hooks (`conftest.py`)

```python
def pytest_django_fast_template_ready(config, alias):
    """Run once on the template DB right after snapshot creation and before FILE_COPY cloning."""

def pytest_django_fast_prefork(config):
    """Run once in the parent right before gc.freeze() and os.fork()."""

def pytest_django_fast_worker_init(config, worker_id):
    """Run once in each forked worker before it claims its first test."""
```

## Companion recipes (Docker / CI)

Pair `pytest-django-fast` with ephemeral tmpfs PostgreSQL + Unix domain socket mounting for the biggest wall-time drop:

```yaml
# docker-compose.test.yml
volumes:
  test_pg_socket: {}

services:
  postgres:
    volumes:
      - test_pg_socket:/var/run/postgresql
    tmpfs:
      - /var/lib/postgresql:rw,size=4g
    command: >-
      postgres
      -c fsync=off
      -c synchronous_commit=off
      -c full_page_writes=off
      -c wal_level=minimal
      -c max_wal_senders=0
      -c autovacuum=off
      -c shared_buffers=512MB
      -c max_connections=200
      -c jit=off

  django:
    volumes:
      - test_pg_socket:/var/run/postgresql
```

In `settings/test.py`:

```python
import os

if os.path.exists("/var/run/postgresql/.s.PGSQL.5432"):
    DATABASES["default"]["HOST"] = "/var/run/postgresql"
    DATABASES["default"]["PORT"] = ""
```

## Caveats & requirements

- **Linux `os.fork()`:** `--fast-prefork` uses POSIX `os.fork()` (ideal for Linux Docker containers and CI). On Windows (or when `pytest-xdist` `-n` is active), it warns and falls back cleanly to normal pytest execution.
- **Pre-fork hygiene:** Avoid starting background threads, event loops (e.g. Playwright), or persistent sockets during `AppConfig.ready()` or in `fast_prewarm_modules` before `os.fork()`.
- **PostgreSQL permissions:** `_test_snapshot` restoration executes `SET LOCAL session_replication_role = 'replica'`, which requires a PostgreSQL superuser role (the default in local/CI Postgres containers).
- **Non-PostgreSQL backends:** Snapshot reset, migration fingerprinting, and `FILE_COPY` cloning are PostgreSQL-only and automatically fall through to Django's defaults on SQLite/MySQL.

## License

BSD-3-Clause.
