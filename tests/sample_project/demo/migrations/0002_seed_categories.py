from django.db import migrations


def seed_categories(apps, schema_editor):
    Category = apps.get_model("demo", "Category")
    Category.objects.bulk_create(
        [
            Category(code="HYD", name="Hydraulics", meta={"seeded": True}),
            Category(code="ENG", name="Engine", meta={"seeded": True}),
        ]
    )


class Migration(migrations.Migration):
    dependencies = [("demo", "0001_initial")]

    operations = [
        migrations.RunPython(seed_categories, migrations.RunPython.noop),
    ]
