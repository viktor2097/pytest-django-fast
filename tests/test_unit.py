from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from pytest_django_fast.db_reset import configure_db_reset
from pytest_django_fast.prefork import (
    PreForkConfig,
    discover_test_work_units,
    parse_worker_count,
)
from pytest_django_fast.static_cache import (
    clear_static_cache,
    install_static_cache,
    preload_static_dir,
)


def _fake_pytest_config(
    root: Path,
    *,
    args: list[str] | None = None,
    collectonly: bool = False,
    ignore: list[str] | None = None,
    ignore_glob: list[str] | None = None,
    markexpr: str = "",
    python_files: list[str] | None = None,
    testpaths: list[str] | None = None,
):
    ini = {
        "norecursedirs": [".git", "__pycache__", "node_modules"],
        "python_files": python_files or ["test_*.py", "tests.py"],
        "testpaths": testpaths or ["."],
    }
    return SimpleNamespace(
        args=args or [],
        rootpath=root,
        invocation_params=SimpleNamespace(dir=root),
        option=SimpleNamespace(
            collectonly=collectonly,
            ignore=ignore or [],
            ignore_glob=ignore_glob or [],
            markexpr=markexpr,
        ),
        getini=lambda key: ini.get(key, []),
    )


def test_parse_worker_count():
    assert parse_worker_count("auto") >= 1
    assert parse_worker_count("logical") >= 1
    assert parse_worker_count("4") == 4
    assert parse_worker_count("0") == 0
    with pytest.raises(ValueError):
        parse_worker_count("-1")


def test_configure_db_reset_rejects_unsafe_schema_identifiers():
    with pytest.raises(ValueError, match="Invalid PostgreSQL schema"):
        configure_db_reset(extra_schemas=["bad; DROP TABLE x"])
    configure_db_reset(extra_schemas=[])


def test_discover_work_units_respects_ignores_priority_and_large_sharding(tmp_path: Path):
    (tmp_path / "app_a").mkdir()
    (tmp_path / "app_b").mkdir()
    (tmp_path / "e2e").mkdir()

    (tmp_path / "app_a" / "test_small.py").write_text("def test_a(): pass\n")
    (tmp_path / "app_a" / "tests.py").write_text("def test_b(): pass\n")
    (tmp_path / "app_a" / "helper.py").write_text("x = 1\n")
    (tmp_path / "app_b" / "test_migration_flow.py").write_text("def test_m(): pass\n")
    (tmp_path / "app_b" / "test_big.py").write_text("x = 1\n" * 500)
    (tmp_path / "e2e" / "test_browser.py").write_text("def test_e2e(): pass\n")

    cfg = _fake_pytest_config(tmp_path, ignore=["e2e"])
    pf = PreForkConfig(
        n_workers=4,
        priority_patterns=("migration",),
        shard_min_bytes=1000,
        shard_count=4,
    )
    units = discover_test_work_units(cfg, pf)
    assert units is not None

    # Migration file sorts first; big file expands into 4 shards; helper & e2e excluded.
    assert units[0] == ("app_b/test_migration_flow.py", 0, 1)
    big_units = [u for u in units if u[0] == "app_b/test_big.py"]
    assert big_units == [
        ("app_b/test_big.py", 0, 4),
        ("app_b/test_big.py", 1, 4),
        ("app_b/test_big.py", 2, 4),
        ("app_b/test_big.py", 3, 4),
    ]
    paths = {u[0] for u in units}
    assert paths == {
        "app_a/test_small.py",
        "app_a/tests.py",
        "app_b/test_migration_flow.py",
        "app_b/test_big.py",
    }


def test_discover_work_units_returns_none_for_nodeids_collectonly_and_item_markers(
    tmp_path: Path,
):
    (tmp_path / "test_one.py").write_text("def test_x(): pass\n")
    (tmp_path / "e2e").mkdir()
    (tmp_path / "e2e" / "test_ui.py").write_text("def test_ui(): pass\n")

    pf = PreForkConfig(
        n_workers=4,
        item_level_paths=("e2e",),
        item_level_markers=("e2e",),
    )

    assert discover_test_work_units(_fake_pytest_config(tmp_path, collectonly=True), pf) is None
    assert (
        discover_test_work_units(_fake_pytest_config(tmp_path, args=["test_one.py::test_x"]), pf)
        is None
    )
    # Selecting `-m e2e` falls back to item-level collection; `-m "not e2e"` does not.
    assert (
        discover_test_work_units(_fake_pytest_config(tmp_path, ignore=["e2e"], markexpr="e2e"), pf)
        is None
    )
    assert (
        discover_test_work_units(
            _fake_pytest_config(tmp_path, ignore=["e2e"], markexpr="not e2e"), pf
        )
        is not None
    )
    # Unignored item_level_paths directory triggers fallback.
    assert discover_test_work_units(_fake_pytest_config(tmp_path), pf) is None


def test_static_cache_serves_preloaded_bytes_and_preserves_subsequent_monkeypatch(
    tmp_path: Path,
):
    from django.conf import settings

    if not settings.configured:
        settings.configure(DEFAULT_CHARSET="utf-8")

    from django.contrib.staticfiles.handlers import StaticFilesHandlerMixin
    from django.http import HttpResponse
    from django.test import RequestFactory

    clear_static_cache()
    dist = tmp_path / "dist"
    (dist / "js").mkdir(parents=True)
    (dist / "js" / "app.js").write_bytes(b"console.log('hi');")

    cache = preload_static_dir(dist, url_prefix="/static/dist/")
    assert "/static/dist/js/app.js" in cache

    uninstall = install_static_cache(dist, url_prefix="/static/dist/")
    try:
        rf = RequestFactory()
        dummy = StaticFilesHandlerMixin()

        resp = dummy.serve(rf.get("/static/dist/js/app.js"))
        assert resp.content == b"console.log('hi');"
        assert "immutable" in resp["Cache-Control"]
        assert "javascript" in resp["Content-Type"]

        # Subsequent monkeypatch wraps our cached handler cleanly (e.g. latency tests).
        intercepted: list[str] = []
        wrapped = StaticFilesHandlerMixin.serve

        def spy(self, request):
            intercepted.append(request.path)
            return wrapped(self, request)

        StaticFilesHandlerMixin.serve = spy
        try:
            resp2 = dummy.serve(rf.get("/static/dist/js/app.js"))
            assert resp2.content == b"console.log('hi');"
            assert intercepted == ["/static/dist/js/app.js"]
        finally:
            StaticFilesHandlerMixin.serve = wrapped

        # Non-cached URLs delegate to original serve.
        assert isinstance(resp, HttpResponse)
    finally:
        uninstall()
        clear_static_cache()


def test_unblock_django_db_supports_stash_key_and_legacy_global(monkeypatch):
    import contextlib
    import sys
    import types

    from pytest_django_fast.db_clone import _unblock_django_db

    events: list[str] = []

    class FakeBlocker:
        def __init__(self, label: str) -> None:
            self.label = label

        @contextlib.contextmanager
        def unblock(self):
            events.append(f"enter:{self.label}")
            try:
                yield
            finally:
                events.append(f"exit:{self.label}")

    # pytest-django >= 4.11 stores the blocker on config.stash[blocking_manager_key]
    key = pytest.StashKey()
    fake_plugin = types.SimpleNamespace(blocking_manager_key=key)
    fake_pkg = types.SimpleNamespace(plugin=fake_plugin)
    monkeypatch.setitem(sys.modules, "pytest_django", fake_pkg)
    monkeypatch.setitem(sys.modules, "pytest_django.plugin", fake_plugin)

    stash = pytest.Stash()
    stash[key] = FakeBlocker("stash")
    cfg = types.SimpleNamespace(stash=stash)

    with _unblock_django_db(cfg):
        events.append("body:stash")
    assert events == ["enter:stash", "body:stash", "exit:stash"]

    # Older pytest-django exposed module-level _blocking_manager
    events.clear()
    legacy_plugin = types.SimpleNamespace(_blocking_manager=FakeBlocker("legacy"))
    legacy_pkg = types.SimpleNamespace(plugin=legacy_plugin)
    monkeypatch.setitem(sys.modules, "pytest_django", legacy_pkg)
    monkeypatch.setitem(sys.modules, "pytest_django.plugin", legacy_plugin)

    with _unblock_django_db(None):
        events.append("body:legacy")
    assert events == ["enter:legacy", "body:legacy", "exit:legacy"]


def test_install_fast_db_patches_without_kwargs_preserves_configured_options(tmp_path: Path):
    from pytest_django_fast import db_reset

    sentinel = tmp_path / "extra.py"
    sentinel.write_text("X = 1\n")
    try:
        db_reset.configure_db_reset(
            extra_schemas=["_ftg9"],
            extra_fingerprint_paths=[sentinel],
            restart_identity=True,
        )
        # Re-entering without explicit config kwargs (as ensure_worker_databases
        # does right before os.fork()) must NOT clobber configured options.
        db_reset.install_fast_db_patches(
            patch_keepdb=False,
            patch_transactional_teardown=False,
        )
        assert db_reset._configured_extra_schemas == ("_ftg9",)
        assert db_reset._configured_extra_paths == (sentinel.resolve(),)
        assert db_reset._configured_restart_identity is True
    finally:
        db_reset.configure_db_reset(
            extra_schemas=[],
            extra_fingerprint_paths=[],
            restart_identity=False,
        )


def test_resolve_db_suffix_modes_and_pg_identifier_limit(tmp_path: Path):
    import os

    from pytest_django_fast.db_clone import _fit_pg_ident, resolve_db_suffix

    assert resolve_db_suffix(None) == (None, False)
    assert resolve_db_suffix("") == (None, False)

    wt_a = tmp_path / "worktree-a"
    wt_b = tmp_path / "worktree-b"
    wt_a.mkdir()
    wt_b.mkdir()
    sfx_a1, eph_a = resolve_db_suffix("auto", rootpath=wt_a)
    sfx_a2, _ = resolve_db_suffix("worktree", rootpath=wt_a)
    sfx_b, _ = resolve_db_suffix("auto", rootpath=wt_b)
    assert sfx_a1 == sfx_a2
    assert sfx_a1 != sfx_b
    assert sfx_a1.startswith("wt_")
    assert eph_a is False

    pid_sfx, eph_pid = resolve_db_suffix("ephemeral")
    assert pid_sfx == f"pid_{os.getpid()}"
    assert eph_pid is True

    custom_sfx, eph_custom = resolve_db_suffix("Agent-01 / feature")
    assert custom_sfx == "agent_01_feature"
    assert eph_custom is False

    with pytest.raises(ValueError, match="Invalid database suffix"):
        resolve_db_suffix("///")

    # Respects PostgreSQL's 63-byte NAMEDATALEN limit including _gw{N} suffix.
    long_name = _fit_pg_ident("test_" + ("very_long_db_name_" * 4), "wt_12345678", reserve_bytes=5)
    assert len(long_name.encode("utf-8")) + 5 <= 63


def test_discover_work_units_falls_back_when_lastfailed_has_entries(tmp_path: Path):
    (tmp_path / "test_a.py").write_text("def test_a(): pass\n")
    cfg = _fake_pytest_config(tmp_path)
    cfg.option.lf = True
    cfg.cache = SimpleNamespace(get=lambda key, default=None: {"test_a.py::test_a": True})
    assert discover_test_work_units(cfg, PreForkConfig(n_workers=2)) is None

    # Empty lastfailed cache does not force fallback.
    cfg.cache = SimpleNamespace(get=lambda key, default=None: {})
    assert discover_test_work_units(cfg, PreForkConfig(n_workers=2)) is not None


def test_describe_exit_status_formats_signals_codes_and_premature_exit():
    import signal

    from pytest_django_fast.prefork import _describe_exit_status

    sig_msg = _describe_exit_status(2, 999, -int(signal.SIGKILL), missing_done=True)
    assert "gw2" in sig_msg
    assert "SIGKILL" in sig_msg

    code_msg = _describe_exit_status(1, 888, 137, missing_done=True)
    assert "gw1" in code_msg
    assert "137" in code_msg

    prem_msg = _describe_exit_status(0, 777, 0, missing_done=True)
    assert "prematurely" in prem_msg
