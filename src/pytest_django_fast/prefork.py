"""Pre-fork parallel runner with post-fork parallel test collection.

Standard ``pytest-xdist`` spawns N independent Python processes that each run
``django.setup()``, import every Django app, and collect the full test suite.

Instead, ``PreForkRunner`` runs ``django.setup()`` and shared module prewarming
once in the parent, freezes the heap with ``gc.freeze()`` for Linux Copy-on-Write
sharing, and ``os.fork()``s N worker processes:

* For large multi-file suites, workers steal and collect individual test files
  in parallel via ``session.perform_collect()`` (automatically sharding large
  pure-function files so no single file pins a worker tail).
* For small suites, ``::`` nodeids, ``--lf`` runs, or configured item-level
  markers/paths (such as parametrized browser E2E smoke tests), the parent
  collects upfront and distributes balanced item chunks while keeping
  class/module/package fixtures on the same worker.
* Passing ``session`` as ``nextitem`` on the last item of each chunk tears down
  all function/class/module fixtures (including ``monkeypatch``) *before*
  claiming or importing the next file, while keeping session-scoped fixtures
  (``django_db_setup``, browser sessions) alive for the entire worker lifetime.
* Workers stream pytest-serialized ``TestReport`` / ``CollectReport`` messages
  over length-prefixed pipes so the parent replays real pytest hooks
  (``--junitxml``, ``--lf``, ``-r``, ``--durations``, live progress, hang
  diagnosis, and ``coverage.py`` / ``pytest-cov`` merging). Any worker dying by
  signal, OOM, premature exit, or startup exception fails the session cleanly.
"""

from __future__ import annotations

import collections
import contextlib
import fnmatch
import gc
import importlib
import multiprocessing
import os
import pickle
import random
import selectors
import shutil
import signal
import struct
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from _pytest.tmpdir import TempPathFactory
from django.db import connections

from pytest_django_fast.db_clone import (
    drop_worker_databases,
    ensure_worker_databases,
    worker_db_name,
)

# pytest-django attaches this class-scoped autouse fixture to every test item
# to support unittest.TestCase; it holds no user-defined shared state across
# plain pytest functions, so ignoring it allows large function-only files to
# shard cleanly across workers.
_BUILTIN_SHARED_FIXTURES = frozenset({"_django_setup_unittest"})
_FRAME_HDR = struct.Struct(">I")


@dataclass(frozen=True)
class PreForkConfig:
    n_workers: int
    chunk_size: int | None = None
    create_db: bool = False
    fast_db: bool = True
    db_suffix: str | None = None
    ephemeral_db: bool = False
    profile: bool = False
    prewarm_modules: tuple[str, ...] = ()
    priority_patterns: tuple[str, ...] = ("migration",)
    item_level_paths: tuple[str, ...] = ()
    item_level_markers: tuple[str, ...] = ("e2e",)
    single_item_markers: tuple[str, ...] = ("e2e",)
    shard_min_bytes: int = 80 * 1024
    shard_count: int = 4


@dataclass
class _WorkerState:
    wid: int
    pid: int
    r_fd: int
    buf: bytearray = field(default_factory=bytearray)
    active_nodeid: str | None = None
    active_unit: str | None = None
    seen_call: bool = False
    done_stats: dict | None = None
    error_reported: bool = False
    eof: bool = False


def _write_frame(fd: int, msg: object) -> None:
    payload = pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL)
    data = memoryview(_FRAME_HDR.pack(len(payload)) + payload)
    written = 0
    total = len(data)
    while written < total:
        n = os.write(fd, data[written:])
        if n <= 0:
            raise BrokenPipeError("Short write to parent report pipe")
        written += n


def _extract_worker_coverage() -> bytes | None:
    cov_mod = sys.modules.get("coverage")
    if cov_mod is None:
        return None
    try:
        cov = cov_mod.Coverage.current()
        if cov is None:
            return None
        cov.stop()
        fresh = cov_mod.CoverageData(no_disk=True)
        cov._data = fresh
        collector = getattr(cov, "_collector", None)
        if collector is not None and hasattr(collector, "covdata"):
            collector.covdata = fresh
        return cov.get_data().dumps()
    except Exception:
        return None


def _merge_worker_coverage(raw_bytes: bytes) -> None:
    cov_mod = sys.modules.get("coverage")
    if cov_mod is None:
        return
    try:
        cov = cov_mod.Coverage.current()
        if cov is None:
            return
        tmp = cov_mod.CoverageData(no_disk=True)
        tmp.loads(raw_bytes)
        cov.get_data().update(tmp)
    except Exception:
        pass


def _describe_exit_status(wid: int, pid: int, exit_code: int, *, missing_done: bool) -> str:
    if exit_code < 0:
        sig = -exit_code
        try:
            sig_name = signal.Signals(sig).name
        except ValueError:
            sig_name = f"SIG{sig}"
        return f"Worker gw{wid} (pid {pid}) was killed by signal {sig} ({sig_name})"
    if exit_code > 0:
        return f"Worker gw{wid} (pid {pid}) exited unexpectedly with code {exit_code}"
    if missing_done:
        return f"Worker gw{wid} (pid {pid}) exited prematurely without finishing its run"
    return f"Worker gw{wid} (pid {pid}) crashed"


def parse_worker_count(raw: str) -> int:
    val = raw.strip().lower()
    if val in ("auto", "logical"):
        return os.cpu_count() or 1
    count = int(val)
    if count < 0:
        raise ValueError(f"Worker count must be >= 0, got {count}")
    return count


def item_shared_scope(item: pytest.Item) -> str | None:
    """Return the first non-builtin package/module/class fixture scope on ``item``."""
    fi = getattr(item, "_fixtureinfo", None)
    if fi is None:
        return None
    for fname in fi.names_closure:
        if fname in _BUILTIN_SHARED_FIXTURES:
            continue
        fdefs = fi.name2fixturedefs.get(fname)
        if fdefs and fdefs[-1].scope in ("package", "module", "class"):
            return fdefs[-1].scope
    return None


def partition_items(
    items: Sequence[pytest.Item],
    *,
    chunk_size: int,
    priority_patterns: Sequence[str] = ("migration",),
) -> list[list[pytest.Item]]:
    """Group items so class/module/package fixtures stay on one worker while
    pure function-scoped files split into balanced chunks."""
    shared_buckets: dict[tuple[str, ...], list[pytest.Item]] = collections.OrderedDict()
    func_buckets: dict[str, list[pytest.Item]] = collections.OrderedDict()

    for item in items:
        shared_scope = item_shared_scope(item)
        if shared_scope == "class":
            cls = item.getparent(pytest.Class)
            key = ("class", str(item.path), cls.name if cls else "")
            shared_buckets.setdefault(key, []).append(item)
        elif shared_scope in ("module", "package"):
            key = ("mod", str(item.path))
            shared_buckets.setdefault(key, []).append(item)
        else:
            func_buckets.setdefault(str(item.path), []).append(item)

    groups: list[list[pytest.Item]] = list(shared_buckets.values())
    for file_items in func_buckets.values():
        for start in range(0, len(file_items), chunk_size):
            groups.append(file_items[start : start + chunk_size])

    def _priority(grp: list[pytest.Item]) -> tuple[int, int]:
        nodeid = grp[0].nodeid
        for idx, pat in enumerate(priority_patterns):
            if pat and pat in nodeid:
                return (idx, -len(grp))
        return (len(priority_patterns), -len(grp))

    groups.sort(key=_priority)
    return groups


def discover_test_work_units(
    config: pytest.Config,
    pf_config: PreForkConfig,
) -> list[tuple[str, int, int]] | None:
    """Fast filesystem discovery of test modules for post-fork parallel collection.

    Returns ``(rel_path, shard_idx, n_shards)`` work units, or ``None`` when the
    run should fall back to standard upfront item-level collection.
    """
    if config.option.collectonly:
        return None
    raw_args = list(config.args)
    if any("::" in a for a in raw_args):
        return None

    # When `--lf` has cached failures, fall back to upfront collection so
    # LFPlugin narrows down to only the failing items before forking.
    if getattr(config.option, "lf", False):
        cache = getattr(config, "cache", None)
        if cache is not None and cache.get("cache/lastfailed", None):
            return None

    # If the user explicitly selected an item-level marker (e.g. `-m e2e` rather
    # than `-m "not e2e"`), fall back to upfront item-level collection so
    # parametrized tests within a single file can still spread across workers.
    markexpr = (getattr(config.option, "markexpr", None) or "").strip()
    if markexpr and pf_config.item_level_markers:
        tokens = set(markexpr.replace("(", " ").replace(")", " ").split())
        for marker in pf_config.item_level_markers:
            if marker in tokens and f"not {marker}" not in markexpr:
                return None

    inv_dir = Path(str(config.invocation_params.dir)).resolve()
    root_dir = Path(str(config.rootpath)).resolve()

    ignored_paths: list[Path] = []
    for ign in getattr(config.option, "ignore", None) or ():
        p = Path(ign)
        ignored_paths.append((inv_dir / p).resolve() if not p.is_absolute() else p.resolve())
    ignore_globs: list[str] = list(getattr(config.option, "ignore_glob", None) or ())
    norecurse: list[str] = list(config.getini("norecursedirs") or ())
    py_patterns: list[str] = list(config.getini("python_files") or ("test_*.py", "*_test.py"))

    item_level_roots: list[Path] = []
    for rel in pf_config.item_level_paths:
        if not rel:
            continue
        p = Path(rel)
        item_level_roots.append((root_dir / p).resolve() if not p.is_absolute() else p.resolve())

    def _is_item_level(path: Path) -> bool:
        return any(path == r or r in path.parents for r in item_level_roots)

    def _is_ignored(path: Path) -> bool:
        for ign in ignored_paths:
            if path == ign or ign in path.parents:
                return True
        if ignore_globs:
            rel = str(path.relative_to(root_dir)) if path.is_relative_to(root_dir) else str(path)
            if any(fnmatch.fnmatch(rel, g) or fnmatch.fnmatch(path.name, g) for g in ignore_globs):
                return True
        return False

    search_roots: list[Path] = []
    if raw_args:
        for a in raw_args:
            p = Path(a)
            search_roots.append((inv_dir / p).resolve() if not p.is_absolute() else p.resolve())
    else:
        testpaths = config.getini("testpaths") or ["."]
        for tp in testpaths:
            search_roots.append((root_dir / tp).resolve())

    discovered: list[Path] = []
    seen: set[Path] = set()

    for target in search_roots:
        if not target.exists() or _is_ignored(target):
            continue
        if target.is_file():
            if _is_item_level(target):
                return None
            if target not in seen:
                seen.add(target)
                discovered.append(target)
            continue
        for dirpath, dirnames, filenames in os.walk(target):
            cur_dir = Path(dirpath)
            if _is_ignored(cur_dir):
                dirnames[:] = []
                continue
            if _is_item_level(cur_dir):
                return None
            dirnames[:] = [
                d
                for d in sorted(dirnames)
                if not any(fnmatch.fnmatch(d, pat) for pat in norecurse)
                and not _is_ignored(cur_dir / d)
            ]
            for fname in sorted(filenames):
                if not any(fnmatch.fnmatch(fname, pat) for pat in py_patterns):
                    continue
                fpath = cur_dir / fname
                if _is_ignored(fpath) or fpath in seen:
                    continue
                if _is_item_level(fpath):
                    return None
                seen.add(fpath)
                discovered.append(fpath)

    if not discovered:
        return None

    def _file_priority(path: Path) -> tuple[int, int, str]:
        s = str(path)
        size = path.stat().st_size
        for idx, pat in enumerate(pf_config.priority_patterns):
            if pat and pat in s:
                return (idx, -size, s)
        return (len(pf_config.priority_patterns), -size, s)

    discovered.sort(key=_file_priority)

    units: list[tuple[str, int, int]] = []
    min_bytes = pf_config.shard_min_bytes
    n_shards = max(1, pf_config.shard_count)
    for p in discovered:
        try:
            rel = str(p.relative_to(inv_dir))
        except ValueError:
            rel = str(p)
        if min_bytes > 0 and n_shards > 1 and p.stat().st_size >= min_bytes:
            for shard in range(n_shards):
                units.append((rel, shard, n_shards))
        else:
            units.append((rel, 0, 1))
    return units


def _prewarm_parent(config: pytest.Config, pf_config: PreForkConfig) -> None:
    """Import URLconf and configured heavy modules once before ``os.fork()`` so
    forked workers share compiled code and schemas via Copy-on-Write."""
    from django.conf import settings

    root_urlconf = getattr(settings, "ROOT_URLCONF", None)
    if isinstance(root_urlconf, str) and root_urlconf:
        with contextlib.suppress(Exception):
            importlib.import_module(root_urlconf)

    for mod_name in pf_config.prewarm_modules:
        if mod_name:
            importlib.import_module(mod_name)

    config.hook.pytest_django_fast_prefork(config=config)


class PreForkRunner:
    """Pytest plugin hooks implementing pre-fork parallel test execution."""

    def __init__(self, pf_config: PreForkConfig, *, t_start: float) -> None:
        self.pf_config = pf_config
        self.t_start = t_start
        self._deferred_units: list[tuple[str, int, int]] | None = None
        self._worker_stats: list[dict] = []
        self._run_wall: float = 0.0

    def pytest_collection(self, session: pytest.Session) -> list[pytest.Item] | None:
        if self.pf_config.n_workers <= 1 or not hasattr(os, "fork"):
            return None
        units = discover_test_work_units(session.config, self.pf_config)
        if units is None or len(units) < max(self.pf_config.n_workers * 3, 24):
            return None
        self._deferred_units = units
        session.items = []
        return []

    def pytest_runtestloop(self, session: pytest.Session) -> bool | None:
        if session.testsfailed and not session.config.option.continue_on_collection_errors:
            raise session.Interrupted(f"{session.testsfailed} error during collection")
        if session.config.option.collectonly:
            return True
        if self.pf_config.n_workers <= 1 or not hasattr(os, "fork"):
            return None

        if self._deferred_units is not None:
            return self._run_parallel_files(session, self._deferred_units)

        if not session.items:
            return True

        single_markers = set(self.pf_config.single_item_markers)
        has_single_marker = bool(single_markers) and any(
            any(item.get_closest_marker(m) is not None for m in single_markers)
            for item in session.items
        )
        effective_chunk = (
            self.pf_config.chunk_size
            if self.pf_config.chunk_size is not None
            else (1 if has_single_marker else 8)
        )
        groups = partition_items(
            session.items,
            chunk_size=effective_chunk,
            priority_patterns=self.pf_config.priority_patterns,
        )
        n_workers = min(self.pf_config.n_workers, len(groups))
        if n_workers <= 1:
            return None

        t_collect = time.perf_counter() - self.t_start
        print(
            f"[django-fast] collected {len(session.items)} items in {t_collect:.2f}s "
            f"-> {n_workers} workers ({len(groups)} chunks)",
            flush=True,
        )
        return self._fork_and_run(
            session,
            n_workers=n_workers,
            worker_fn=lambda wid, w_fd, next_idx, fail_cnt: self._run_item_worker(
                session, groups, next_idx, fail_cnt, wid, w_fd, n_workers
            ),
        )

    def pytest_terminal_summary(
        self,
        terminalreporter,
        exitstatus: int,
        config: pytest.Config,
    ) -> None:
        if not self._worker_stats:
            return

        if self.pf_config.profile:
            all_durs: list[tuple[float, str, int]] = []
            for r in self._worker_stats:
                for dur, nodeid in r.get("durations", []):
                    all_durs.append((dur, nodeid, r["wid"]))
            all_durs.sort(reverse=True)
            terminalreporter.write_line("\n[django-fast profile] slowest 20 items:")
            for dur, nodeid, wid in all_durs[:20]:
                terminalreporter.write_line(f"  {dur:6.2f}s  gw{wid:<2d}  {nodeid}")
            terminalreporter.write_line("[django-fast profile] per-worker wall:")
            for r in sorted(self._worker_stats, key=lambda x: -x["wall"]):
                terminalreporter.write_line(
                    f"  gw{r['wid']:<2d}: {r['wall']:5.2f}s "
                    f"({r['passed']} tests, collect={r.get('collect_wall', 0):.2f}s)"
                )

        if not getattr(config.option, "quiet", 0) or self.pf_config.profile:
            worker_times = [r["wall"] for r in self._worker_stats]
            wt_str = (
                f"{min(worker_times):.2f}/"
                f"{sorted(worker_times)[len(worker_times) // 2]:.2f}/"
                f"{max(worker_times):.2f}s"
            )
            terminalreporter.write_line(
                f"[django-fast] {len(self._worker_stats)} workers "
                f"(min/med/max: {wt_str}) in {self._run_wall:.2f}s"
            )

    def _run_parallel_files(
        self, session: pytest.Session, work_units: list[tuple[str, int, int]]
    ) -> bool:
        n_workers = min(self.pf_config.n_workers, len(work_units))
        n_files = len({path for path, _, _ in work_units})
        t_discover = time.perf_counter() - self.t_start
        print(
            f"[django-fast] discovered {n_files} test files ({len(work_units)} work units) "
            f"in {t_discover:.2f}s -> {n_workers} workers (parallel collection)",
            flush=True,
        )
        return self._fork_and_run(
            session,
            n_workers=n_workers,
            worker_fn=lambda wid, w_fd, next_idx, fail_cnt: self._run_file_worker(
                session, work_units, next_idx, fail_cnt, wid, w_fd, n_workers
            ),
        )

    def _emit_worker_crash(
        self,
        session: pytest.Session,
        ws: _WorkerState,
        message: str,
    ) -> None:
        if ws.active_nodeid:
            nodeid = ws.active_nodeid
            fspath = nodeid.split("::", 1)[0]
            when = "teardown" if ws.seen_call else "call"
            rep = pytest.TestReport(
                nodeid=nodeid,
                location=(fspath, None, nodeid),
                keywords={},
                outcome="failed",
                longrepr=message,
                when=when,
            )
            rep.worker_id = f"gw{ws.wid}"
            session.config.hook.pytest_runtest_logreport(report=rep)
            if when == "call":
                td = pytest.TestReport(
                    nodeid=nodeid,
                    location=(fspath, None, nodeid),
                    keywords={},
                    outcome="passed",
                    longrepr=None,
                    when="teardown",
                )
                td.worker_id = f"gw{ws.wid}"
                session.config.hook.pytest_runtest_logreport(report=td)
        else:
            rep = pytest.CollectReport(
                nodeid=ws.active_unit or f"gw{ws.wid}",
                outcome="failed",
                longrepr=message,
                result=[],
            )
            session.config.hook.pytest_collectreport(report=rep)

    def _handle_worker_message(
        self,
        session: pytest.Session,
        ws: _WorkerState,
        msg: tuple,
    ) -> None:
        kind = msg[0]
        if kind == "testreport":
            rep = session.config.hook.pytest_report_from_serializable(
                config=session.config, data=msg[1]
            )
            if rep is not None:
                rep.worker_id = f"gw{ws.wid}"
                if rep.when == "call":
                    ws.seen_call = True
                elif rep.when == "teardown":
                    ws.active_nodeid = None
                    ws.seen_call = False
                session.config.hook.pytest_runtest_logreport(report=rep)
        elif kind == "start":
            ws.active_nodeid = msg[1]
            ws.seen_call = False
        elif kind == "unit":
            ws.active_unit = msg[1]
        elif kind == "collected":
            if self._deferred_units is not None:
                session.testscollected += msg[1]
        elif kind == "collectreport":
            rep = session.config.hook.pytest_report_from_serializable(
                config=session.config, data=msg[1]
            )
            if rep is not None:
                session.config.hook.pytest_collectreport(report=rep)
        elif kind == "coverage":
            _merge_worker_coverage(msg[1])
        elif kind == "worker_error":
            ws.error_reported = True
            self._emit_worker_crash(session, ws, msg[1])
        elif kind == "done":
            ws.done_stats = msg[1]
            ws.active_nodeid = None
            ws.seen_call = False

    def _fork_and_run(
        self,
        session: pytest.Session,
        *,
        n_workers: int,
        worker_fn,
    ) -> bool:
        ensure_worker_databases(
            n_workers,
            create_db=self.pf_config.create_db,
            on_template_ready=lambda alias: session.config.hook.pytest_django_fast_template_ready(
                config=session.config, alias=alias
            ),
            pytest_config=session.config,
            db_suffix=self.pf_config.db_suffix,
            use_fast_db=self.pf_config.fast_db,
        )
        try:
            _prewarm_parent(session.config, self.pf_config)

            connections.close_all()
            gc.collect()
            if hasattr(gc, "freeze"):
                gc.freeze()

            next_idx = multiprocessing.Value("i", 0)
            fail_cnt = multiprocessing.Value("i", 0)
            workers: list[_WorkerState] = []
            sel = selectors.DefaultSelector()

            try:
                for wid in range(n_workers):
                    r_fd, w_fd = os.pipe()
                    pid = os.fork()
                    if pid == 0:
                        os.close(r_fd)
                        for prev in workers:
                            os.close(prev.r_fd)
                        worker_fn(wid, w_fd, next_idx, fail_cnt)
                        # Unreachable; safeguard against unexpected return.
                        os._exit(1)
                    else:
                        os.close(w_fd)
                        ws = _WorkerState(wid=wid, pid=pid, r_fd=r_fd)
                        workers.append(ws)
                        sel.register(r_fd, selectors.EVENT_READ, ws)

                while sel.get_map():
                    try:
                        events = sel.select()
                    except InterruptedError:
                        continue
                    for key, _ in events:
                        ws = key.data
                        chunk = os.read(ws.r_fd, 65536)
                        if not chunk:
                            ws.eof = True
                            sel.unregister(ws.r_fd)
                            os.close(ws.r_fd)
                            continue
                        ws.buf.extend(chunk)
                        buf = ws.buf
                        pos = 0
                        blen = len(buf)
                        while blen - pos >= 4:
                            (frame_len,) = _FRAME_HDR.unpack_from(buf, pos)
                            end = pos + 4 + frame_len
                            if end > blen:
                                break
                            msg = pickle.loads(memoryview(buf)[pos + 4 : end])
                            pos = end
                            self._handle_worker_message(session, ws, msg)
                        if pos:
                            del buf[:pos]

                for ws in workers:
                    _, status = os.waitpid(ws.pid, 0)
                    exit_code = os.waitstatus_to_exitcode(status)
                    if ws.done_stats is None or exit_code != 0:
                        if not ws.error_reported:
                            detail = _describe_exit_status(
                                ws.wid,
                                ws.pid,
                                exit_code,
                                missing_done=(ws.done_stats is None),
                            )
                            if ws.active_nodeid:
                                detail += f" while running {ws.active_nodeid}"
                            elif ws.active_unit:
                                detail += f" while processing {ws.active_unit}"
                            self._emit_worker_crash(session, ws, detail)
                    elif ws.buf and not ws.error_reported:
                        detail = (
                            f"Worker gw{ws.wid} (pid {ws.pid}) closed with "
                            f"{len(ws.buf)} truncated trailing bytes on report pipe"
                        )
                        self._emit_worker_crash(session, ws, detail)
            except KeyboardInterrupt:
                active = [
                    f"gw{ws.wid}={ws.active_nodeid or ws.active_unit}"
                    for ws in workers
                    if ws.active_nodeid or ws.active_unit
                ]
                if active:
                    print(
                        f"\n[django-fast] interrupted; active workers: {', '.join(active)}",
                        flush=True,
                    )
                for ws in workers:
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(ws.pid, signal.SIGTERM)
                for ws in workers:
                    if not ws.eof:
                        with contextlib.suppress(KeyError, ValueError):
                            sel.unregister(ws.r_fd)
                        with contextlib.suppress(OSError):
                            os.close(ws.r_fd)
                        ws.eof = True
                for ws in workers:
                    with contextlib.suppress(ChildProcessError):
                        os.waitpid(ws.pid, 0)
                raise
            finally:
                sel.close()

            self._worker_stats = [ws.done_stats for ws in workers if ws.done_stats is not None]
            self._run_wall = time.perf_counter() - self.t_start
            return True
        finally:
            if self.pf_config.ephemeral_db and self.pf_config.db_suffix:
                connections.close_all()
                with contextlib.suppress(Exception):
                    drop_worker_databases(
                        n_workers,
                        db_suffix=self.pf_config.db_suffix,
                        include_template=True,
                    )

    def _init_worker(
        self, session: pytest.Session, wid: int, n_workers: int
    ) -> tuple[Path, object]:
        from django.conf import settings

        gc.set_threshold(50000, 50, 50)
        random.seed()
        os.environ["PYTEST_XDIST_WORKER"] = f"gw{wid}"

        has_pg = False
        # Point every non-mirror PostgreSQL alias to this worker's cloned DB.
        for alias, cfg in settings.DATABASES.items():
            if (cfg.get("TEST") or {}).get("MIRROR"):
                continue
            if connections[alias].vendor != "postgresql":
                continue
            has_pg = True
            worker_db = worker_db_name(
                alias,
                wid,
                db_suffix=self.pf_config.db_suffix,
                n_workers=n_workers,
            )
            cfg.setdefault("TEST", {})["NAME"] = worker_db
            connections[alias].settings_dict.setdefault("TEST", {})["NAME"] = worker_db

        # Parent already handled --create-db + FILE_COPY cloning before fork;
        # workers attach straight to their cloned PostgreSQL DBs via --reuse-db.
        if has_pg:
            if hasattr(session.config.option, "create_db"):
                session.config.option.create_db = False
            if hasattr(session.config.option, "reuse_db"):
                session.config.option.reuse_db = True

        wtmp = Path(tempfile.mkdtemp(prefix=f"pytest-fast-gw{wid}-"))
        session.config._tmp_path_factory = TempPathFactory(
            given_basetemp=wtmp,
            retention_count=1,
            retention_policy="none",
            trace=session.config.trace.get("tmpdir"),
            _ispytest=True,
        )

        # Silence child terminal output while keeping the terminalreporter
        # plugin registered for pytest internals.
        devnull = open(os.devnull, "w")  # noqa: SIM115
        tr = session.config.pluginmanager.get_plugin("terminalreporter")
        if tr is not None:
            tr._tw._file = devnull

        session.config.hook.pytest_django_fast_worker_init(config=session.config, worker_id=wid)
        return wtmp, devnull

    def _run_items_loop(
        self,
        session: pytest.Session,
        wid: int,
        n_workers: int,
        w_fd: int,
        fail_cnt,
        claim_chunk,
    ) -> None:
        wtmp: Path | None = None
        devnull = None
        exit_code = 0
        passed = collected = 0
        durations: list[tuple[float, str]] = []
        item_durs: dict[str, float] = {}
        collect_wall = 0.0
        t_w0 = time.perf_counter()

        try:
            wtmp, devnull = self._init_worker(session, wid, n_workers)
            maxfail = getattr(session.config.option, "maxfail", 0) or 0
            track_profile = self.pf_config.profile

            def _hit_maxfail() -> bool:
                return bool(maxfail and fail_cnt.value >= maxfail)

            def _record_failure() -> None:
                with fail_cnt.get_lock():
                    fail_cnt.value += 1

            class _WorkerReporter:
                def pytest_collectreport(self, report: pytest.CollectReport) -> None:
                    if report.failed:
                        _record_failure()
                    if report.failed or report.skipped:
                        data = session.config.hook.pytest_report_to_serializable(
                            config=session.config, report=report
                        )
                        if data is not None:
                            _write_frame(w_fd, ("collectreport", data))

                def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
                    nonlocal passed
                    if track_profile:
                        item_durs[report.nodeid] = (
                            item_durs.get(report.nodeid, 0.0) + report.duration
                        )
                        if report.when == "teardown":
                            durations.append((item_durs.pop(report.nodeid, 0.0), report.nodeid))
                    if report.when == "call" and report.passed and not hasattr(report, "wasxfail"):
                        passed += 1
                    elif report.failed and not hasattr(report, "wasxfail"):
                        _record_failure()

                    data = session.config.hook.pytest_report_to_serializable(
                        config=session.config, report=report
                    )
                    if data is not None:
                        _write_frame(w_fd, ("testreport", data))

            session.config.pluginmanager.register(_WorkerReporter(), "_django_fast_recorder")

            def _claim_timed() -> list[pytest.Item] | None:
                nonlocal collect_wall, collected
                if _hit_maxfail():
                    return None
                t0 = time.perf_counter()
                unit_label, items = claim_chunk()
                collect_wall += time.perf_counter() - t0
                if items:
                    collected += len(items)
                    if unit_label:
                        _write_frame(w_fd, ("unit", unit_label))
                    _write_frame(w_fd, ("collected", len(items)))
                return items

            cur = _claim_timed()
            while cur is not None:
                for i, item in enumerate(cur):
                    if _hit_maxfail():
                        break
                    _write_frame(w_fd, ("start", item.nodeid))
                    nxt = cur[i + 1] if i + 1 < len(cur) else session
                    item.ihook.pytest_runtest_protocol(item=item, nextitem=nxt)
                cur = _claim_timed()
            session._setupstate.teardown_exact(None)
        except BaseException:
            import traceback

            exit_code = 1
            with contextlib.suppress(OSError):
                _write_frame(
                    w_fd,
                    ("worker_error", f"WORKER gw{wid} CRASH:\n{traceback.format_exc()}"),
                )
        finally:
            with contextlib.suppress(Exception):
                connections.close_all()
            if wtmp is not None:
                shutil.rmtree(wtmp, ignore_errors=True)
            if devnull is not None:
                with contextlib.suppress(Exception):
                    devnull.close()

            cov_bytes = _extract_worker_coverage()
            if cov_bytes:
                with contextlib.suppress(OSError):
                    _write_frame(w_fd, ("coverage", cov_bytes))

            if exit_code == 0:
                with contextlib.suppress(OSError):
                    _write_frame(
                        w_fd,
                        (
                            "done",
                            {
                                "wid": wid,
                                "wall": time.perf_counter() - t_w0,
                                "collect_wall": collect_wall,
                                "collected": collected,
                                "passed": passed,
                                "durations": durations,
                            },
                        ),
                    )
            with contextlib.suppress(OSError):
                os.close(w_fd)
            os._exit(exit_code)

    def _run_item_worker(
        self,
        session: pytest.Session,
        groups: list[list[pytest.Item]],
        next_idx,
        fail_cnt,
        wid: int,
        w_fd: int,
        n_workers: int,
    ) -> None:
        def _claim() -> tuple[str | None, list[pytest.Item] | None]:
            with next_idx.get_lock():
                idx = next_idx.value
                if idx >= len(groups):
                    return None, None
                next_idx.value = idx + 1
            grp = groups[idx]
            return (grp[0].nodeid if grp else None), grp

        self._run_items_loop(session, wid, n_workers, w_fd, fail_cnt, _claim)

    def _run_file_worker(
        self,
        session: pytest.Session,
        work_units: list[tuple[str, int, int]],
        next_idx,
        fail_cnt,
        wid: int,
        w_fd: int,
        n_workers: int,
    ) -> None:
        def _claim_file_items() -> tuple[str | None, list[pytest.Item] | None]:
            while True:
                with next_idx.get_lock():
                    idx = next_idx.value
                    if idx >= len(work_units):
                        return None, None
                    next_idx.value = idx + 1
                rel_path, shard, n_shards = work_units[idx]
                _write_frame(w_fd, ("unit", rel_path))
                items = list(session.perform_collect(args=[rel_path], genitems=True))
                if not items:
                    continue
                if n_shards > 1:
                    if any(item_shared_scope(it) is not None for it in items):
                        if shard != 0:
                            continue
                    else:
                        items = items[shard::n_shards]
                if items:
                    return rel_path, items

        self._run_items_loop(session, wid, n_workers, w_fd, fail_cnt, _claim_file_items)
