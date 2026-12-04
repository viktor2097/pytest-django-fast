from django.db import models


class Category(models.Model):
    code = models.CharField(max_length=32, unique=True)
    name = models.CharField(max_length=100)
    meta = models.JSONField(default=dict)

    class Meta:
        ordering = ["id"]


class Item(models.Model):
    category = models.ForeignKey(Category, on_delete=models.CASCADE, related_name="items")
    title = models.CharField(max_length=100)
    qty = models.IntegerField(default=1)
