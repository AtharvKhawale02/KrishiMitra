from django.apps import AppConfig


class DetectionConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'detection'
    
    def ready(self):
        """
        Import the checks module to register system checks.
        """
        from . import checks  # noqa
