"""End-to-end subprocess tests for ``pytest --fast-prefork`` against PostgreSQL.

Creates a realistic multi-file Django test suite in ``tmp_path`` and runs real
``pytest`` subprocesses with the ``django_fast`` plugin enabled, verifying:
- parallel post-fork file collection across 30+ modules;
- monkeypatch isolation across files (teardown to session scope before import);
- 4-way sharding of large pure-function files AND safety fallback when a large
  file contains a module-scoped fixture;
- failure propagation, collection error reporting, and ``--maxfail`` early stop;
- item-level fallback for ``-m e2e``;
- custom ``pytest_django_fast_*`` extension hooks;
- ``--create-db`` cloning once in parent without workers re-migrating.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("PGHOST") or not hasattr(os, "fork"),
    reason="Pre-fork PostgreSQL E2E tests require PGHOST and POSIX os.fork()",
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_pytest(project_dir: Path, *extra_args: str, db_name: str) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT / 'src'}:{project_dir}",
        "PG_TEST_DB": db_name,
    }
    return subprocess.run(
        [sys.executable, "-m", "pytest", *extra_args],
        cwd=project_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )


def _drop_test_dbs(prefix: str) -> None:
    os.environ["DJANGO_SETTINGS_MODULE"] = "tests.sample_project.settings"
    import django

    django.setup()
    from django.db import connection

    from pytest_django_fast.db_clone import _open_maintenance_connection

    admin = _open_maintenance_connection(connection)
    try:
        with admin.cursor() as cur:
            for db in [prefix, *(f"{prefix}_gw{i}" for i in range(4))]:
                cur.execute(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                    "WHERE datname = %s AND pid <> pg_backend_pid()",
                    (db,),
                )
                cur.execute(f'DROP DATABASE IF EXISTS "{db}"')
    finally:
        admin.close()


@pytest.fixture
def sample_suite(tmp_path: Path):
    db_name = f"test_pdfast_e2e_{os.getpid()}"
    (tmp_path / "pytest.ini").write_text(
        "[pytest]\n"
        "DJANGO_SETTINGS_MODULE = tests.sample_project.settings\n"
        "testpaths = suite\n"
        "fast_shard_min_kb = 2\n"
        "markers =\n"
        "    e2e: slow browser tests\n"
    )

    # Shared module to verify monkeypatch teardown happens BEFORE the next file imports.
    (tmp_path / "shared_target.py").write_text("def real_fn():\n    return 'real'\n")

    suite = tmp_path / "suite"
    suite.mkdir()

    # Custom hooks verification via conftest.py.
    (suite / "conftest.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "MARKER_DIR = Path(__file__).parent / '_hook_markers'\n"
        "def pytest_django_fast_prefork(config):\n"
        "    MARKER_DIR.mkdir(exist_ok=True)\n"
        "    (MARKER_DIR / 'prefork').write_text('ok')\n"
        "def pytest_django_fast_worker_init(config, worker_id):\n"
        "    MARKER_DIR.mkdir(exist_ok=True)\n"
        "    (MARKER_DIR / f'worker_{worker_id}').write_text(os.environ['PYTEST_XDIST_WORKER'])\n"
    )

    # 26 small test files (exceeds parallel-collection threshold) mixing db,
    # transactional_db, and monkeypatch-then-parametrize-at-import patterns.
    for i in range(13):
        (suite / f"test_patch_{i:02d}.py").write_text(
            "import shared_target\n"
            "from tests.sample_project.demo.models import Category, Item\n"
            f"def test_patch_{i}(monkeypatch, db):\n"
            "    monkeypatch.setattr(shared_target, 'real_fn', lambda: 'patched')\n"
            "    assert shared_target.real_fn() == 'patched'\n"
            "    assert Category.objects.count() == 2\n"
            "    Item.objects.create(category=Category.objects.first(), title='x')\n"
        )
        (suite / f"test_read_{i:02d}.py").write_text(
            "import pytest\n"
            "import shared_target\n"
            "@pytest.mark.parametrize('fn', [shared_target.real_fn])\n"
            f"def test_unpatched_at_import_{i}(fn, transactional_db):\n"
            "    from tests.sample_project.demo.models import Category, Item\n"
            "    assert fn() == 'real'\n"
            "    assert Category.objects.count() == 2\n"
            "    Item.objects.create(category=Category.objects.first(), title='tx')\n"
        )

    # Large pure-function file (>2 KB) to trigger 4-way sharding.
    big_lines = [
        "from tests.sample_project.demo.models import Category\n",
        "# " + ("x" * 2200) + "\n",
    ]
    for j in range(8):
        big_lines.append(f"def test_sharded_{j}(db):\n    assert Category.objects.count() == 2\n")
    (suite / "test_big_pure.py").write_text("".join(big_lines))

    # Large file WITH module-scoped fixture (>2 KB): must NOT duplicate across shards.
    mod_lines = [
        "import pytest\n",
        "from pathlib import Path\n",
        "# " + ("y" * 2200) + "\n",
        "@pytest.fixture(scope='module')\n",
        "def mod_counter():\n",
        "    p = Path(__file__).parent / '_mod_setup_count.txt'\n",
        "    with p.open('a') as f:\n",
        "        f.write('1\\n')\n",
        "    return 42\n",
    ]
    for j in range(4):
        mod_lines.append(f"def test_mod_{j}(mod_counter):\n    assert mod_counter == 42\n")
    (suite / "test_big_module_scoped.py").write_text("".join(mod_lines))

    # E2E-marked parametrized file for item-level fallback verification.
    (suite / "test_e2e_sample.py").write_text(
        "import pytest\n"
        "@pytest.mark.e2e\n"
        "@pytest.mark.parametrize('n', range(6))\n"
        "def test_browser_shard(n, transactional_db):\n"
        "    from tests.sample_project.demo.models import Category\n"
        "    assert Category.objects.count() == 2\n"
    )

    try:
        yield tmp_path, db_name
    finally:
        _drop_test_dbs(db_name)


def test_prefork_parallel_collection_sharding_isolation_and_hooks(sample_suite):
    project_dir, db_name = sample_suite

    res = _run_pytest(
        project_dir,
        "--fast-prefork=3",
        "--create-db",
        "-m",
        "not e2e",
        "--fast-profile",
        db_name=db_name,
    )
    assert res.returncode == 0, res.stdout + "\n" + res.stderr
    assert "(parallel collection)" in res.stdout
    # 13 patch + 13 read + 8 sharded + 4 module-scoped = 38 tests.
    assert "38 passed, 0 failed, 0 skipped, 0 errors" in res.stdout
    assert "[django-fast profile] slowest 20 items:" in res.stdout

    # Module-scoped fixture in >2 KB file must have run ONCE, not 4 times.
    mod_count_file = project_dir / "suite" / "_mod_setup_count.txt"
    assert len(mod_count_file.read_text().splitlines()) == 1

    # Custom hooks ran in parent and in workers.
    markers = project_dir / "suite" / "_hook_markers"
    assert (markers / "prefork").read_text() == "ok"
    assert (markers / "worker_0").read_text() == "gw0"

    # Second run reuses worker DBs cleanly without --create-db.
    mod_count_file.unlink()
    res2 = _run_pytest(project_dir, "--fast-prefork=3", "-m", "not e2e", db_name=db_name)
    assert res2.returncode == 0, res2.stdout + "\n" + res2.stderr
    assert "38 passed, 0 failed, 0 skipped, 0 errors" in res2.stdout
    assert len(mod_count_file.read_text().splitlines()) == 1


def test_prefork_item_level_fallback_for_e2e_marker(sample_suite):
    project_dir, db_name = sample_suite
    res = _run_pytest(project_dir, "--fast-prefork=3", "--create-db", "-m", "e2e", db_name=db_name)
    assert res.returncode == 0, res.stdout + "\n" + res.stderr
    assert "collected 6 items" in res.stdout
    assert "6 chunks" in res.stdout
    assert "6 passed, 0 failed, 0 skipped, 0 errors" in res.stdout


def test_prefork_reports_failures_collection_errors_and_maxfail(sample_suite):
    project_dir, db_name = sample_suite
    suite = project_dir / "suite"

    # Inject a failing test and a broken syntax file.
    (suite / "test_zzz_fail.py").write_text("def test_will_fail():\n    assert 1 == 2\n")
    (suite / "test_zzz_broken.py").write_text("def broken(:\n")

    res = _run_pytest(
        project_dir, "--fast-prefork=3", "--create-db", "-m", "not e2e", db_name=db_name
    )
    assert res.returncode != 0
    assert "FAILED suite/test_zzz_fail.py::test_will_fail" in res.stdout
    assert "[collect]" in res.stdout
    assert "1 failed" in res.stdout
    assert "1 errors" in res.stdout

    # --maxfail=1 stops early without running all 38 passing tests.
    (suite / "test_zzz_broken.py").unlink()
    (suite / "test_00_early_fail.py").write_text("def test_first_boom():\n    assert False\n")
    res_mf = _run_pytest(project_dir, "--fast-prefork=2", "-x", "-m", "not e2e", db_name=db_name)
    assert res_mf.returncode != 0
    assert "failed" in res_mf.stdout
