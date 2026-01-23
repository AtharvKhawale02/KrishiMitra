from django.urls import path
from . import api_views

urlpatterns = [
    path('predict/', api_views.predict_api, name='predict_api'),
    path('upload/', api_views.upload_api, name='upload_api'),
]
