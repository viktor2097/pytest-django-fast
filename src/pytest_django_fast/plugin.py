"""pytest11 entry point for ``pytest-django-fast``."""

from __future__ import annotations

import os
import time
import warnings

import pytest

from pytest_django_fast.db_reset import install_fast_db_patches
from pytest_django_fast.prefork import PreForkConfig, PreForkRunner, parse_worker_count


class _HookSpecs:
    """Extension hooks projects can implement in their ``conftest.py``."""

    @pytest.hookspec
    def pytest_django_fast_template_ready(self, config: pytest.Config, alias: str) -> None:
        """Called once on the template test DB right after snapshot creation and
        before ``FILE_COPY`` cloning into worker DBs (e.g. to create auxiliary
        schemas)."""

    @pytest.hookspec
    def pytest_django_fast_prefork(self, config: pytest.Config) -> None:
        """Called once in the parent right before ``gc.freeze()`` and ``os.fork()``
        (e.g. to pre-import heavy modules or preload in-memory static assets)."""

    @pytest.hookspec
    def pytest_django_fast_worker_init(self, config: pytest.Config, worker_id: int) -> None:
        """Called once inside each forked worker before executing tests."""


def pytest_addhooks(pluginmanager: pytest.PytestPluginManager) -> None:
    pluginmanager.add_hookspecs(_HookSpecs)


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("django-fast", "pytest-django-fast accelerations")
    group.addoption(
        "--fast-prefork",
        action="store",
        default=None,
        metavar="N|auto",
        help="Run tests in N pre-forked workers (or 'auto' for cpu_count) with "
        "parallel post-fork collection and automatic FILE_COPY DB cloning.",
    )
    group.addoption(
        "--fast-chunk-size",
        action="store",
        type=int,
        default=None,
        help="Override item chunk size when pre-fork uses item-level splitting.",
    )
    group.addoption(
        "--fast-profile",
        action="store_true",
        default=False,
        help="Print slowest tests and per-worker wall/collect timings after a pre-fork run.",
    )
    group.addoption(
        "--no-fast-db",
        action="store_true",
        default=False,
        help="Disable PostgreSQL _test_snapshot reset and migration-fingerprint --reuse-db.",
    )
    group.addoption(
        "--fast-restart-identity",
        action="store_true",
        default=False,
        help="Pass RESTART IDENTITY when truncating dirty PostgreSQL tables.",
    )

    parser.addini(
        "fast_db",
        type="bool",
        default=True,
        help="Enable PostgreSQL _test_snapshot fast reset and --reuse-db fingerprinting.",
    )
    parser.addini(
        "fast_extra_schemas",
        type="linelist",
        default=[],
        help="Additional PostgreSQL schemas whose non-empty tables are truncated on reset.",
    )
    parser.addini(
        "fast_fingerprint_paths",
        type="linelist",
        default=[],
        help="Extra files or directories included in the --reuse-db migration fingerprint.",
    )
    parser.addini(
        "fast_restart_identity",
        type="bool",
        default=False,
        help="Always reset PostgreSQL sequences on dirty-table truncation.",
    )
    parser.addini(
        "fast_prewarm_modules",
        type="linelist",
        default=[],
        help="Dotted module paths imported once in the parent before os.fork().",
    )
    parser.addini(
        "fast_priority_patterns",
        type="linelist",
        default=["migration"],
        help="Substrings matched against test paths/nodeids to schedule slowest tests first.",
    )
    parser.addini(
        "fast_item_level_paths",
        type="linelist",
        default=[],
        help=(
            "Paths (relative to rootdir) that use upfront item-level splitting "
            "instead of file-level collection."
        ),
    )
    parser.addini(
        "fast_item_level_markers",
        type="linelist",
        default=["e2e"],
        help="Markers that trigger upfront item-level splitting when selected with -m.",
    )
    parser.addini(
        "fast_single_item_markers",
        type="linelist",
        default=["e2e"],
        help="Markers whose items default to chunk size 1 under --fast-prefork.",
    )
    parser.addini(
        "fast_shard_min_kb",
        type="string",
        default="80",
        help="Minimum test file size (KB) for 4-way parallel sharding (0 disables).",
    )


def _is_xdist_active(config: pytest.Config) -> bool:
    numprocesses = getattr(config.option, "numprocesses", None)
    return bool(numprocesses) or bool(os.environ.get("PYTEST_XDIST_WORKER"))


@pytest.hookimpl(trylast=True)
def pytest_configure(config: pytest.Config) -> None:
    t_start = time.perf_counter()

    fast_db_enabled = bool(config.getini("fast_db")) and not config.getoption("no_fast_db")
    if fast_db_enabled:
        root_dir = str(config.rootpath)
        extra_paths = [
            p if os.path.isabs(p) else os.path.join(root_dir, p)
            for p in (config.getini("fast_fingerprint_paths") or ())
            if p.strip()
        ]
        restart_identity = bool(
            config.getoption("fast_restart_identity") or config.getini("fast_restart_identity")
        )
        install_fast_db_patches(
            patch_keepdb=True,
            patch_transactional_teardown=True,
            extra_schemas=tuple(
                s.strip() for s in (config.getini("fast_extra_schemas") or ()) if s.strip()
            ),
            extra_fingerprint_paths=extra_paths,
            restart_identity=restart_identity,
        )

    raw_prefork = config.getoption("fast_prefork")
    if not raw_prefork:
        return

    if _is_xdist_active(config):
        warnings.warn(
            "pytest-django-fast: ignoring --fast-prefork because pytest-xdist is active.",
            stacklevel=1,
        )
        return

    if not hasattr(os, "fork"):
        warnings.warn(
            "pytest-django-fast: os.fork() is unavailable on this platform; "
            "falling back to single-process execution.",
            stacklevel=1,
        )
        return

    n_workers = parse_worker_count(raw_prefork)
    if n_workers <= 1:
        return

    # Capture --create-db for parent template creation + FILE_COPY cloning;
    # forked workers always connect to their freshly cloned worker DBs via --reuse-db.
    create_db = bool(getattr(config.option, "create_db", False))
    if not create_db and hasattr(config.option, "reuse_db"):
        config.option.reuse_db = True

    try:
        shard_min_kb = int(str(config.getini("fast_shard_min_kb") or "80").strip())
    except ValueError:
        shard_min_kb = 80

    pf_config = PreForkConfig(
        n_workers=n_workers,
        chunk_size=config.getoption("fast_chunk_size"),
        create_db=create_db,
        profile=bool(
            config.getoption("fast_profile") or os.environ.get("PYTEST_DJANGO_FAST_PROFILE")
        ),
        prewarm_modules=tuple(
            m.strip() for m in (config.getini("fast_prewarm_modules") or ()) if m.strip()
        ),
        priority_patterns=tuple(
            p.strip() for p in (config.getini("fast_priority_patterns") or ()) if p.strip()
        ),
        item_level_paths=tuple(
            p.strip() for p in (config.getini("fast_item_level_paths") or ()) if p.strip()
        ),
        item_level_markers=tuple(
            m.strip() for m in (config.getini("fast_item_level_markers") or ()) if m.strip()
        ),
        single_item_markers=tuple(
            m.strip() for m in (config.getini("fast_single_item_markers") or ()) if m.strip()
        ),
        shard_min_bytes=max(0, shard_min_kb) * 1024,
    )
    config.pluginmanager.register(
        PreForkRunner(pf_config, t_start=t_start),
        "_pytest_django_fast_prefork",
    )
