"""In-memory static asset cache for ``live_server`` and browser E2E tests.

Django's ``StaticFilesHandler`` runs ``staticfiles.finders.find()`` across all
installed apps and opens files from disk on every request. When parallel browser
workers load dozens of content-hashed JS/CSS chunks at once, that turns into
hundreds of milliseconds of redundant disk I/O per page load.

Preloading the built static directory once in the parent before ``os.fork()``
shares the bytes across all workers via Linux Copy-on-Write and adds immutable
``Cache-Control`` headers so Chromium reuses chunks from its in-memory HTTP
cache.
"""

from __future__ import annotations

import mimetypes
from collections.abc import Callable
from pathlib import Path

from django.http import HttpResponse

_ASSET_CACHE: dict[str, tuple[bytes, str]] = {}


def preload_static_dir(
    directory: str | Path,
    *,
    url_prefix: str = "/static/dist/",
) -> dict[str, tuple[bytes, str]]:
    """Read all files under ``directory`` into an in-memory ``path -> (bytes, mime)`` map."""
    root = Path(directory)
    if not root.is_dir():
        return _ASSET_CACHE
    prefix = "/" + url_prefix.strip("/") + "/"
    for file in root.rglob("*"):
        if not file.is_file():
            continue
        rel = file.relative_to(root).as_posix()
        key = prefix + rel
        if key in _ASSET_CACHE:
            continue
        content_type, _ = mimetypes.guess_type(file.name)
        _ASSET_CACHE[key] = (
            file.read_bytes(),
            content_type or "application/octet-stream",
        )
    return _ASSET_CACHE


def clear_static_cache() -> None:
    """Empty the in-memory static asset map (useful in tests)."""
    _ASSET_CACHE.clear()


def install_static_cache(
    directory: str | Path,
    *,
    url_prefix: str = "/static/dist/",
    cache_control: str = "public, max-age=31536000, immutable",
) -> Callable[[], None]:
    """Patch ``StaticFilesHandlerMixin.serve`` to serve ``url_prefix`` from memory.

    Returns a teardown callback that restores the original ``serve`` method.
    Monkeypatches applied *after* this call still wrap ``cached_serve`` cleanly
    (e.g. tests that intentionally inject network latency on a single chunk).
    """
    from django.contrib.staticfiles.handlers import StaticFilesHandlerMixin

    prefix = "/" + url_prefix.strip("/") + "/"
    cache = preload_static_dir(directory, url_prefix=prefix)
    original_serve = StaticFilesHandlerMixin.serve

    def cached_serve(self, request):
        hit = cache.get(request.path)
        if hit is not None:
            body, content_type = hit
            response = HttpResponse(body, content_type=content_type)
            response["Cache-Control"] = cache_control
            return response
        response = original_serve(self, request)
        if request.path.startswith(prefix):
            response["Cache-Control"] = cache_control
        return response

    StaticFilesHandlerMixin.serve = cached_serve

    def uninstall() -> None:
        StaticFilesHandlerMixin.serve = original_serve

    return uninstall
