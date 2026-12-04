"""Generate a realistic multi-app Django project with parametrized tests.

Designed as an apples-to-apples benchmark suite for comparing stock
``pytest-django``, ``pytest-xdist``, ``django-fastmig``, and
``pytest-django-fast`` on PostgreSQL.

Usage::

    python benchmarks/gen_project.py benchmarks/demo_project
    python benchmarks/gen_project.py benchmarks/demo_project \\
        --apps 6 --models 15 --rounds 18 --cases 40
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

SCALAR_FIELD_DEFS = [
    "models.IntegerField(default=0)",
    "models.TextField(blank=True, default='')",
    "models.BooleanField(default=False)",
    "models.DecimalField(max_digits=10, decimal_places=2, default=0)",
    "models.CharField(max_length=60, blank=True, default='')",
    "models.JSONField(default=dict, blank=True)",
]


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content).lstrip("\n"), encoding="utf-8")


def _makemigrations(project_dir: Path, name: str) -> None:
    env = dict(os.environ)
    env["DJANGO_SETTINGS_MODULE"] = "proj.settings"
    env.pop("FASTMIG", None)
    result = subprocess.run(
        [sys.executable, "manage.py", "makemigrations", "--noinput", "-n", name],
        cwd=project_dir,
        env=env,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"makemigrations ({name}) failed:\n{result.stdout}\n{result.stderr}")


def _latest_migration_name(app_dir: Path) -> str:
    mig_dir = app_dir / "migrations"
    files = sorted(p.stem for p in mig_dir.glob("[0-9]*.py") if p.is_file())
    if not files:
        raise RuntimeError(f"No migrations found in {mig_dir}")
    return files[-1]


def _write_models(
    project_dir: Path,
    apps: list[str],
    schema: dict[str, dict[str, list[tuple[str, str]]]],
) -> None:
    for app in apps:
        lines = ["from django.db import models", ""]
        for model, fields in schema[app].items():
            lines.append(f"class {model}(models.Model):")
            for fname, fdef in fields:
                lines.append(f"    {fname} = {fdef}")
            lines.append("")
            lines.append("    class Meta:")
            lines.append("        ordering = ['id']")
            lines.append("")
        (project_dir / app / "models.py").write_text("\n".join(lines), encoding="utf-8")


def _generate_tests(
    project_dir: Path,
    apps: list[str],
    models_per_app: int,
    cases: int,
) -> int:
    """Write 6 test modules per app (36 files for 6 apps) using pytest.mark.parametrize.

    Returns the approximate number of generated test cases.
    """
    m0_cases = max(12, cases)
    query_cases = max(10, cases)
    view_cases = max(8, cases // 2)
    tx_cases = max(6, cases // 2)
    tx_tc_cases = max(4, cases // 4)
    unit_cases = max(10, cases)

    # Extra helper payload in test_01_models.py ensures the file exceeds the
    # default 10 KB large-file sharding threshold so 4-way sharding is exercised.
    big_table_rows = ",\n".join(
        f'                ({i}, "sku-{i:04d}", "region-{i % 5}", '
        f"{(i * 17) % 1000}, {i % 2 == 0!r})"
        for i in range(180)
    )

    for app_idx, app in enumerate(apps):
        next_app = apps[(app_idx + 1) % len(apps)]
        cap = app.capitalize()
        next_cap = next_app.capitalize()
        m0 = f"{cap}Model0"
        m1 = f"{cap}Model1"
        m2 = f"{cap}Model2"
        m_last = f"{cap}Model{models_per_app - 1}"
        next_m0 = f"{next_cap}Model0"

        test_dir = project_dir / app / "tests"
        test_dir.mkdir(parents=True, exist_ok=True)
        (test_dir / "__init__.py").write_text("", encoding="utf-8")

        # 1. Large pure-function django_db file (>= 10 KB -> exercises 4-way sharding)
        _write(
            test_dir / "test_01_models.py",
            f"""
            import pytest
            from django.db.models import Count

            from {app}.models import {m0}, {m1}, {m2}

            CATALOG_FIXTURES = [
{big_table_rows}
            ]


            @pytest.mark.django_db
            @pytest.mark.parametrize("idx", range({m0_cases}))
            def test_{app}_create_and_fetch(idx):
                row_id, sku, region, amount, active = CATALOG_FIXTURES[idx % len(CATALOG_FIXTURES)]
                obj = {m0}.objects.create(name=f"{{sku}}-{{idx}}", code=f"c-{{row_id}}-{{idx}}")
                fetched = {m0}.objects.get(pk=obj.pk)
                assert fetched.name == f"{{sku}}-{{idx}}"
                assert fetched.code == f"c-{{row_id}}-{{idx}}"
                assert region.startswith("region-")
                assert isinstance(amount, int)
                assert isinstance(active, bool)


            @pytest.mark.django_db
            @pytest.mark.parametrize("idx", range({m0_cases}))
            def test_{app}_update_and_delete(idx):
                obj = {m1}.objects.create(name=f"before-{{idx}}", code=f"u-{{idx}}")
                {m1}.objects.filter(pk=obj.pk).update(name=f"after-{{idx}}")
                obj.refresh_from_db()
                assert obj.name == f"after-{{idx}}"
                deleted, _ = {m1}.objects.filter(pk=obj.pk).delete()
                assert deleted >= 1


            @pytest.mark.django_db
            @pytest.mark.parametrize("batch_size", [3 + (i % 5) for i in range({m0_cases})])
            def test_{app}_bulk_create_and_aggregate(batch_size):
                objs = [
                    {m2}(name=f"bulk-{{batch_size}}-{{j}}", code=f"b-{{j}}")
                    for j in range(batch_size)
                ]
                {m2}.objects.bulk_create(objs)
                agg = {m2}.objects.filter(name__startswith=f"bulk-{{batch_size}}-").aggregate(
                    total=Count("id")
                )
                assert agg["total"] == batch_size
            """,
        )

        # 2. Cross-app queries and filtering
        _write(
            test_dir / "test_02_queries.py",
            f"""
            import pytest

            from {app}.models import {m0}, {m1}, {m_last}
            from {next_app}.models import {next_m0}


            @pytest.mark.django_db
            @pytest.mark.parametrize("idx", range({query_cases}))
            def test_{app}_filter_and_ordering(idx):
                prefix = f"q-{{idx}}"
                {m0}.objects.bulk_create([
                    {m0}(name=f"{{prefix}}-b", code="b"),
                    {m0}(name=f"{{prefix}}-a", code="a"),
                    {m0}(name=f"{{prefix}}-c", code="c"),
                ])
                names = list(
                    {m0}.objects.filter(name__startswith=prefix)
                    .order_by("name")
                    .values_list("name", flat=True)
                )
                assert names == [f"{{prefix}}-a", f"{{prefix}}-b", f"{{prefix}}-c"]


            @pytest.mark.django_db
            @pytest.mark.parametrize("idx", range({query_cases}))
            def test_{app}_cross_app_query(idx):
                local = {m_last}.objects.create(name=f"local-{{idx}}", code=f"l-{{idx}}")
                remote = {next_m0}.objects.create(name=f"remote-{{idx}}", code=f"r-{{idx}}")
                extra = {m1}.objects.create(name=f"extra-{{idx}}", code=f"e-{{idx}}")
                assert {m_last}.objects.filter(pk=local.pk).exists()
                assert {next_m0}.objects.filter(pk=remote.pk).exists()
                assert {m1}.objects.filter(pk=extra.pk).count() == 1
            """,
        )

        # 3. Django test client / view / JSON response tests
        _write(
            test_dir / "test_03_views.py",
            f"""
            import json
            import pytest

            from {app}.models import {m1}


            @pytest.mark.django_db
            @pytest.mark.parametrize("idx", range({view_cases}))
            def test_{app}_list_view(client, idx):
                {m1}.objects.create(name=f"view-item-{{idx}}", code=f"v-{{idx}}")
                resp = client.get("/api/{app}/items/?prefix=view-item-")
                assert resp.status_code == 200
                data = resp.json()
                assert data["app"] == "{app}"
                assert data["count"] >= 1


            @pytest.mark.django_db
            @pytest.mark.parametrize("idx", range({view_cases}))
            def test_{app}_create_view(client, idx):
                payload = {{"name": f"posted-{{idx}}", "code": f"p-{{idx}}"}}
                resp = client.post(
                    "/api/{app}/create/",
                    data=json.dumps(payload),
                    content_type="application/json",
                )
                assert resp.status_code == 201
                body = resp.json()
                assert body["name"] == f"posted-{{idx}}"
                assert {m1}.objects.filter(pk=body["id"]).exists()
            """,
        )

        # 4. Transactional DB tests (triggers full flush in stock vs dirty-table reset in fast)
        _write(
            test_dir / "test_04_transactional.py",
            f"""
            import pytest
            from django.contrib.contenttypes.models import ContentType
            from django.db import transaction

            from {app}.models import {m1}, {m2}


            @pytest.mark.django_db(transaction=True)
            @pytest.mark.parametrize("idx", range({tx_cases}))
            def test_{app}_transactional_isolation(idx):
                # Previous transactional tests must have been completely cleaned up.
                assert {m1}.objects.count() == 0
                assert {m2}.objects.count() == 0
                # Reference tables (ContentType) must remain intact after reset.
                assert ContentType.objects.filter(app_label="{app}").exists()

                with transaction.atomic():
                    {m1}.objects.create(name=f"tx-{{idx}}", code=f"tx-{{idx}}")
                    {m2}.objects.create(name=f"tx2-{{idx}}", code=f"tx2-{{idx}}")

                assert {m1}.objects.count() == 1
                assert {m2}.objects.count() == 1
            """,
        )

        # 5. Classic Django TransactionTestCase subclasses
        tx_lines = [
            "from django.contrib.contenttypes.models import ContentType",
            "from django.db import transaction",
            "from django.test import TransactionTestCase",
            "",
            f"from {app}.models import {m1}",
            "",
            "",
            f"class {cap}TransactionTests(TransactionTestCase):",
        ]
        for k in range(tx_tc_cases):
            tag = f"ttc-{k:02d}"
            tx_lines.extend(
                [
                    f"    def test_committed_write_{k:02d}(self):",
                    f"        self.assertEqual({m1}.objects.count(), 0)",
                    f'        ct = ContentType.objects.filter(app_label="{app}")',
                    "        self.assertTrue(ct.exists())",
                    "        with transaction.atomic():",
                    f'            obj = {m1}.objects.create(name="{tag}", code="{tag}")',
                    f'        self.assertEqual({m1}.objects.get(pk=obj.pk).name, "{tag}")',
                    "",
                ]
            )
        (test_dir / "test_05_transaction_testcase.py").write_text(
            "\n".join(tx_lines),
            encoding="utf-8",
        )

        # 6. Pure Python / non-DB unit tests (validation, URL reverse, domain logic)
        _write(
            test_dir / "test_06_unit.py",
            f"""
            import pytest
            from django.urls import reverse

            from {app}.models import {m0}


            @pytest.mark.parametrize("idx", range({unit_cases}))
            def test_{app}_in_memory_model_and_urls(idx):
                inst = {m0}(name=f"mem-{{idx}}", code=f"m-{{idx}}")
                assert inst.name == f"mem-{{idx}}"
                assert inst.code == f"m-{{idx}}"
                assert reverse("{app}-items") == "/api/{app}/items/"
                assert reverse("{app}-create") == "/api/{app}/create/"
            """,
        )

    per_app = 3 * m0_cases + 2 * query_cases + 2 * view_cases + tx_cases + tx_tc_cases + unit_cases
    return len(apps) * per_app


def generate_project(
    dest: Path,
    *,
    num_apps: int = 6,
    models_per_app: int = 15,
    rounds: int = 18,
    cases: int = 40,
    seed: int = 42,
) -> dict[str, int]:
    rng = random.Random(seed)
    dest = dest.resolve()
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)

    apps = [f"app{i}" for i in range(num_apps)]

    # Project package
    _write(dest / "proj" / "__init__.py", "")
    _write(
        dest / "proj" / "settings.py",
        f"""
        import os

        SECRET_KEY = "benchmark-insecure-key"
        DEBUG = True
        ALLOWED_HOSTS = ["*"]
        USE_TZ = True
        TIME_ZONE = "UTC"
        DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
        ROOT_URLCONF = "proj.urls"

        _FASTMIG = ["fastmig"] if os.environ.get("FASTMIG") == "1" else []

        INSTALLED_APPS = [
            *_FASTMIG,
            "django.contrib.auth",
            "django.contrib.contenttypes",
            "django.contrib.sessions",
            *{apps!r},
        ]

        MIDDLEWARE = [
            "django.contrib.sessions.middleware.SessionMiddleware",
            "django.middleware.common.CommonMiddleware",
            "django.contrib.auth.middleware.AuthenticationMiddleware",
        ]

        DATABASES = {{
            "default": {{
                "ENGINE": "django.db.backends.postgresql",
                "NAME": os.environ.get("PGDATABASE", "bench_demo"),
                "USER": os.environ.get("PGUSER", "postgres"),
                "PASSWORD": os.environ.get("PGPASSWORD", "postgres"),
                "HOST": os.environ.get("PGHOST", "localhost"),
                "PORT": os.environ.get("PGPORT", "5432"),
            }}
        }}

        PASSWORD_HASHERS = [
            "django.contrib.auth.hashers.MD5PasswordHasher",
        ]
        """,
    )

    # Views + URLs across all apps
    view_lines = [
        "import json",
        "",
        "from django.http import JsonResponse",
        "from django.views.decorators.csrf import csrf_exempt",
        "",
        *[f"from {app}.models import {app.capitalize()}Model1" for app in apps],
        "",
        "APP_MODELS = {",
        *[f'    "{app}": {app.capitalize()}Model1,' for app in apps],
        "}",
        "",
        "",
        "def list_items(request, app_name: str):",
        "    model = APP_MODELS[app_name]",
        '    prefix = request.GET.get("prefix", "")',
        "    qs = model.objects.all()",
        "    if prefix:",
        "        qs = qs.filter(name__startswith=prefix)",
        '    items = list(qs.values("id", "name", "code")[:50])',
        '    return JsonResponse({"app": app_name, "count": qs.count(), "items": items})',
        "",
        "",
        "@csrf_exempt",
        "def create_item(request, app_name: str):",
        "    model = APP_MODELS[app_name]",
        '    payload = json.loads(request.body or b"{}")',
        '    obj = model.objects.create(name=payload["name"], code=payload.get("code", ""))',
        '    return JsonResponse({"id": obj.pk, "name": obj.name, "code": obj.code}, status=201)',
        "",
    ]
    (dest / "proj" / "views.py").write_text("\n".join(view_lines), encoding="utf-8")

    url_lines = [
        "from django.urls import path",
        "",
        "from proj import views",
        "",
        "urlpatterns = [",
    ]
    for app in apps:
        url_lines.append(
            f'    path("api/{app}/items/", views.list_items, '
            f'{{"app_name": "{app}"}}, name="{app}-items"),'
        )
        url_lines.append(
            f'    path("api/{app}/create/", views.create_item, '
            f'{{"app_name": "{app}"}}, name="{app}-create"),'
        )
    url_lines.extend(["]", ""])
    (dest / "proj" / "urls.py").write_text("\n".join(url_lines), encoding="utf-8")

    _write(
        dest / "manage.py",
        """
        #!/usr/bin/env python
        import os
        import sys


        def main():
            os.environ.setdefault("DJANGO_SETTINGS_MODULE", "proj.settings")
            from django.core.management import execute_from_command_line

            execute_from_command_line(sys.argv)


        if __name__ == "__main__":
            main()
        """,
    )

    _write(
        dest / "pytest.ini",
        """
        [pytest]
        DJANGO_SETTINGS_MODULE = proj.settings
        python_files = test_*.py
        """,
    )

    # Build inter-related model schema across apps
    schema: dict[str, dict[str, list[tuple[str, str]]]] = {}
    all_models: list[tuple[str, str]] = []
    for app in apps:
        (dest / app / "migrations").mkdir(parents=True)
        (dest / app / "__init__.py").write_text("", encoding="utf-8")
        (dest / app / "migrations" / "__init__.py").write_text("", encoding="utf-8")
        schema[app] = {}
        for m in range(models_per_app):
            name = f"{app.capitalize()}Model{m}"
            schema[app][name] = [
                ("name", "models.CharField(max_length=120)"),
                ("code", "models.CharField(max_length=60, blank=True, default='')"),
                ("created_at", "models.DateTimeField(auto_now_add=True)"),
            ]
            all_models.append((app, name))

    def add_relation(app: str, model: str) -> None:
        tapp, tmodel = rng.choice(all_models)
        if (tapp, tmodel) == (app, model):
            return
        fname = f"rel_{tmodel.lower()}_{len(schema[app][model])}"
        kind = rng.choice(["fk", "fk", "fk", "m2m", "o2o"])
        if kind == "fk":
            fdef = (
                f'models.ForeignKey("{tapp}.{tmodel}", '
                f'on_delete=models.CASCADE, related_name="+", null=True, blank=True)'
            )
        elif kind == "m2m":
            fdef = f'models.ManyToManyField("{tapp}.{tmodel}", related_name="+", blank=True)'
        else:
            fdef = (
                f'models.OneToOneField("{tapp}.{tmodel}", '
                f'on_delete=models.CASCADE, related_name="+", null=True, blank=True)'
            )
        schema[app][model].append((fname, fdef))

    for app, model in all_models:
        for _ in range(2):
            add_relation(app, model)

    _write_models(dest, apps, schema)
    _makemigrations(dest, "initial")

    counter = 0
    for r in range(rounds):
        sample_size = max(3, len(all_models) // 6)
        for app, model in rng.sample(all_models, k=sample_size):
            fields = schema[app][model]
            op = rng.choice(["add", "add", "alter", "fk", "remove"])
            counter += 1
            if op == "add":
                fields.append((f"f{counter}", rng.choice(SCALAR_FIELD_DEFS)))
            elif op == "alter":
                for idx, (fn, fd) in enumerate(fields):
                    if fn.startswith("f") and fn[1:].isdigit():
                        if fd.startswith("models.IntegerField"):
                            fields[idx] = (fn, "models.BigIntegerField(default=0)")
                            break
                        if fd.startswith("models.CharField"):
                            fields[idx] = (
                                fn,
                                "models.CharField(max_length=120, blank=True, default='')",
                            )
                            break
            elif op == "fk":
                add_relation(app, model)
            elif op == "remove":
                removable = [
                    idx
                    for idx, (fn, _) in enumerate(fields)
                    if fn.startswith("f") and fn[1:].isdigit()
                ]
                if removable:
                    fields.pop(rng.choice(removable))
        _write_models(dest, apps, schema)
        _makemigrations(dest, f"round_{r + 1:02d}")

    # Append 1 realistic RunPython data migration per app
    for app in apps:
        latest = _latest_migration_name(dest / app)
        next_num = int(latest.split("_", 1)[0]) + 1
        mig_path = dest / app / "migrations" / f"{next_num:04d}_seed_lookup.py"
        model_name = f"{app.capitalize()}Model0"
        _write(
            mig_path,
            f"""
            from django.db import migrations


            def seed_rows(apps, schema_editor):
                Model = apps.get_model("{app}", "{model_name}")
                Model.objects.bulk_create([
                    Model(name=f"seed-{app}-{{i}}", code=f"seed-{{i}}")
                    for i in range(5)
                ])


            class Migration(migrations.Migration):
                dependencies = [
                    ("{app}", "{latest}"),
                ]

                operations = [
                    migrations.RunPython(seed_rows, migrations.RunPython.noop),
                ]
            """,
        )

    approx_tests = _generate_tests(dest, apps, models_per_app, cases)

    migration_count = sum(len(list((dest / app / "migrations").glob("[0-9]*.py"))) for app in apps)
    test_file_count = sum(len(list((dest / app / "tests").glob("test_*.py"))) for app in apps)
    return {
        "apps": num_apps,
        "models": len(all_models),
        "migrations": migration_count,
        "test_files": test_file_count,
        "approx_tests": approx_tests,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", help="Output directory for the generated Django project")
    parser.add_argument("--apps", type=int, default=6, help="Number of Django apps (default: 6)")
    parser.add_argument(
        "--models",
        type=int,
        default=15,
        help="Models per app (default: 15 -> 90 models)",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=18,
        help="Schema evolution migration rounds (default: 18)",
    )
    parser.add_argument(
        "--cases",
        type=int,
        default=40,
        help="Base parametrize fan-out per test function (default: 40)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()

    stats = generate_project(
        Path(args.dest),
        num_apps=args.apps,
        models_per_app=args.models,
        rounds=args.rounds,
        cases=args.cases,
        seed=args.seed,
    )
    print(
        f"Generated benchmark project in {Path(args.dest).resolve()}: "
        f"{stats['apps']} apps, {stats['models']} models, "
        f"{stats['migrations']} migrations, {stats['test_files']} test files "
        f"(~{stats['approx_tests']} parametrized tests)."
    )


if __name__ == "__main__":
    main()
