"""Run an apples-to-apples before/after PostgreSQL benchmark suite.

Compares stock ``pytest-django``, ``pytest-xdist``, ``django-fastmig``, and
``pytest-django-fast`` on a generated multi-app Django project.

Usage::

    python benchmarks/gen_project.py benchmarks/demo_project
    python benchmarks/bench.py benchmarks/demo_project --workers 4
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import re
import subprocess
import sys
import time
from pathlib import Path

PASSED_RE = re.compile(r"(\d+)\s+passed")


@dataclasses.dataclass
class BenchResult:
    group: str
    label: str
    seconds: float
    passed: int


def _pg_env() -> dict[str, str]:
    return {
        "PGHOST": os.environ.get("PGHOST", "localhost"),
        "PGPORT": os.environ.get("PGPORT", "5432"),
        "PGUSER": os.environ.get("PGUSER", "postgres"),
        "PGPASSWORD": os.environ.get("PGPASSWORD", "postgres"),
        "PGDATABASE": os.environ.get("PGDATABASE", "bench_demo"),
    }


def _drop_test_databases(base_db: str) -> None:
    """Drop all test_<base_db>* databases so cold runs start completely clean."""
    import psycopg

    pg = _pg_env()
    prefix = f"test_{base_db}"
    with (
        psycopg.connect(
            host=pg["PGHOST"],
            port=int(pg["PGPORT"]),
            user=pg["PGUSER"],
            password=pg["PGPASSWORD"],
            dbname="postgres",
            autocommit=True,
        ) as conn,
        conn.cursor() as cur,
    ):
        cur.execute(
            "SELECT datname FROM pg_database WHERE datname = %s OR datname LIKE %s",
            (prefix, f"{prefix}_%"),
        )
        dbs = [row[0] for row in cur.fetchall()]
        for db in dbs:
            cur.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname = %s AND pid <> pg_backend_pid()",
                (db,),
            )
            quoted = '"' + db.replace('"', '""') + '"'
            cur.execute(f"DROP DATABASE IF EXISTS {quoted}")


def _run_case(
    project_dir: Path,
    *,
    group: str,
    label: str,
    args: list[str],
    fastmig: bool,
) -> BenchResult:
    env = dict(os.environ)
    env.update(_pg_env())
    env["FASTMIG"] = "1" if fastmig else "0"
    if not fastmig:
        env["FASTMIG_DISABLE"] = "1"
    else:
        env.pop("FASTMIG_DISABLE", None)

    cmd = [sys.executable, "-m", "pytest", "-q", "--tb=short", *args]
    print(f"  Running: {label} ...", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=project_dir,
        env=env,
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - t0

    if proc.returncode != 0:
        raise RuntimeError(
            f"Benchmark '{label}' failed (rc={proc.returncode}) after {elapsed:.2f}s:\n"
            f"CMD: {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-3000:]}\n"
            f"STDERR:\n{proc.stderr[-1500:]}"
        )

    matches = PASSED_RE.findall(proc.stdout)
    passed = int(matches[-1]) if matches else 0
    if passed == 0:
        raise RuntimeError(
            f"Benchmark '{label}' reported 0 passed tests.\nSTDOUT:\n{proc.stdout[-2000:]}"
        )
    print(f"    -> {elapsed:6.2f}s ({passed} passed)", flush=True)
    return BenchResult(group=group, label=label, seconds=elapsed, passed=passed)


def _has_module(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


def _print_table(title: str, rows: list[BenchResult]) -> None:
    if not rows:
        return
    baseline = rows[0].seconds
    print(f"\n### {title}\n")
    print(f"{'Scenario':<52} {'Tests':>7} {'Time':>9} {'Speedup':>9}")
    print("-" * 80)
    for row in rows:
        speedup = baseline / row.seconds if row.seconds > 0 else 0.0
        print(f"{row.label:<52} {row.passed:>7d} {row.seconds:>8.2f}s {speedup:>8.2f}x")


def run_benchmarks(project_dir: Path, *, workers: int, include_xdist: bool) -> list[BenchResult]:
    project_dir = project_dir.resolve()
    base_db = _pg_env()["PGDATABASE"]
    has_fastmig = _has_module("fastmig")
    has_xdist = include_xdist and _has_module("xdist")

    print(
        f"Benchmark project: {project_dir}\n"
        f"Workers: {workers} | django-fastmig: {has_fastmig} | pytest-xdist: {has_xdist}\n"
    )

    results: list[BenchResult] = []
    single_tx_file = "app0/tests/test_04_transactional.py"
    single_sp_file = "app0/tests/test_01_models.py"

    # 1. Stock sequential (cold -> warm -> targeted warm)
    # Note: pass --reuse-db alongside --create-db on cold runs so pytest-django
    # still builds a brand-new DB from scratch (after _drop_test_databases) but
    # preserves it at teardown for the immediately following --reuse-db warm run.
    _drop_test_databases(base_db)
    results.append(
        _run_case(
            project_dir,
            group="cold",
            label="stock pytest (1w)",
            args=["-p", "no:django_fast", "--reuse-db", "--create-db"],
            fastmig=False,
        )
    )
    results.append(
        _run_case(
            project_dir,
            group="warm",
            label="stock pytest --reuse-db (1w)",
            args=["-p", "no:django_fast", "--reuse-db"],
            fastmig=False,
        )
    )
    results.append(
        _run_case(
            project_dir,
            group="single_tx",
            label="stock pytest --reuse-db (1 tx file)",
            args=["-p", "no:django_fast", "--reuse-db", single_tx_file],
            fastmig=False,
        )
    )
    results.append(
        _run_case(
            project_dir,
            group="single_sp",
            label="stock pytest --reuse-db (1 savepoint file)",
            args=["-p", "no:django_fast", "--reuse-db", single_sp_file],
            fastmig=False,
        )
    )

    # 2. Stock sequential + django-fastmig (cold)
    if has_fastmig:
        _drop_test_databases(base_db)
        results.append(
            _run_case(
                project_dir,
                group="cold",
                label="stock pytest + django-fastmig (1w)",
                args=["-p", "no:django_fast", "--create-db"],
                fastmig=True,
            )
        )

    # 3. pytest-xdist (cold -> warm) and pytest-xdist + django-fastmig (cold)
    if has_xdist:
        _drop_test_databases(base_db)
        results.append(
            _run_case(
                project_dir,
                group="cold",
                label=f"pytest-xdist (-n {workers})",
                args=["-p", "no:django_fast", "-n", str(workers), "--reuse-db", "--create-db"],
                fastmig=False,
            )
        )
        results.append(
            _run_case(
                project_dir,
                group="warm",
                label=f"pytest-xdist --reuse-db (-n {workers})",
                args=["-p", "no:django_fast", "-n", str(workers), "--reuse-db"],
                fastmig=False,
            )
        )
        if has_fastmig:
            _drop_test_databases(base_db)
            results.append(
                _run_case(
                    project_dir,
                    group="cold",
                    label=f"pytest-xdist (-n {workers}) + django-fastmig",
                    args=["-p", "no:django_fast", "-n", str(workers), "--create-db"],
                    fastmig=True,
                )
            )

    # 4. pytest-django-fast fast reset alone (1w) and with pytest-xdist
    _drop_test_databases(base_db)
    results.append(
        _run_case(
            project_dir,
            group="cold",
            label="pytest-django-fast (1w, fast reset only)",
            args=["--reuse-db", "--create-db"],
            fastmig=False,
        )
    )
    results.append(
        _run_case(
            project_dir,
            group="warm",
            label="pytest-django-fast --reuse-db (1w, fast reset)",
            args=["--reuse-db"],
            fastmig=False,
        )
    )
    if has_xdist:
        _drop_test_databases(base_db)
        results.append(
            _run_case(
                project_dir,
                group="cold",
                label=f"pytest-xdist (-n {workers}) + pytest-django-fast",
                args=["-n", str(workers), "--reuse-db", "--create-db"],
                fastmig=False,
            )
        )
        results.append(
            _run_case(
                project_dir,
                group="warm",
                label=f"pytest-xdist --reuse-db (-n {workers}) + fast reset",
                args=["-n", str(workers), "--reuse-db"],
                fastmig=False,
            )
        )

    # 5. pytest-django-fast pre-fork without fastmig (cold -> warm -> targeted warm)
    _drop_test_databases(base_db)
    results.append(
        _run_case(
            project_dir,
            group="cold",
            label=f"pytest-django-fast (--fast-prefork={workers})",
            args=[f"--fast-prefork={workers}", "--create-db"],
            fastmig=False,
        )
    )
    results.append(
        _run_case(
            project_dir,
            group="warm",
            label=f"pytest-django-fast --reuse-db (--fast-prefork={workers})",
            args=[f"--fast-prefork={workers}", "--reuse-db"],
            fastmig=False,
        )
    )
    results.append(
        _run_case(
            project_dir,
            group="single_tx",
            label="pytest-django-fast --reuse-db (1 tx file)",
            args=["--reuse-db", single_tx_file],
            fastmig=False,
        )
    )
    results.append(
        _run_case(
            project_dir,
            group="single_sp",
            label="pytest-django-fast --reuse-db (1 savepoint file)",
            args=["--reuse-db", single_sp_file],
            fastmig=False,
        )
    )

    # 5. pytest-django-fast + django-fastmig (cold -> warm)
    if has_fastmig:
        _drop_test_databases(base_db)
        results.append(
            _run_case(
                project_dir,
                group="cold",
                label=f"pytest-django-fast (--fast-prefork={workers}) + django-fastmig",
                args=[f"--fast-prefork={workers}", "--create-db"],
                fastmig=True,
            )
        )
        results.append(
            _run_case(
                project_dir,
                group="warm",
                label=f"pytest-django-fast --reuse-db ({workers}w) + django-fastmig",
                args=[f"--fast-prefork={workers}", "--reuse-db"],
                fastmig=True,
            )
        )

    # Verify full-suite scenarios all ran the exact same test count
    full_counts = {r.passed for r in results if r.group in {"cold", "warm"}}
    if len(full_counts) != 1:
        raise RuntimeError(f"Mismatched full-suite test counts across runs: {full_counts}")

    _print_table(
        "Cold Full Suite (--create-db, fresh PostgreSQL DB)",
        [r for r in results if r.group == "cold"],
    )
    _print_table(
        "Warm Full Suite (--reuse-db, primed PostgreSQL DB)",
        [r for r in results if r.group == "warm"],
    )
    _print_table(
        "Targeted Single File — Transactional DB Tests (--reuse-db)",
        [r for r in results if r.group == "single_tx"],
    )
    _print_table(
        "Targeted Single File — Savepoint DB Tests (--reuse-db)",
        [r for r in results if r.group == "single_sp"],
    )

    _drop_test_databases(base_db)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_dir", help="Path to generated Django benchmark project")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="Parallel worker count for xdist and --fast-prefork",
    )
    parser.add_argument(
        "--no-xdist",
        action="store_true",
        help="Skip pytest-xdist comparison runs",
    )
    args = parser.parse_args()

    run_benchmarks(
        Path(args.project_dir),
        workers=args.workers,
        include_xdist=not args.no_xdist,
    )


if __name__ == "__main__":
    main()
