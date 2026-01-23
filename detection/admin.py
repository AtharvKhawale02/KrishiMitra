from django.contrib import admin
from .models import LeafImage


@admin.register(LeafImage)
class LeafImageAdmin(admin.ModelAdmin):
    list_display = ['id', 'result', 'confidence', 'created_at']
    list_filter = ['result', 'created_at']
    readonly_fields = ['created_at']
