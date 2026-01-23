"""
URL configuration for leafdisease project.

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/5.2/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static
from django.conf.urls.i18n import i18n_patterns
from detection import views as detection_views

# Non-translatable URLs (API, admin, etc.)
urlpatterns = [
    path('admin/', admin.site.urls),
    path('i18n/', include('django.conf.urls.i18n')),
    path('api/trigger-training/', detection_views.trigger_complete_training, name='trigger_complete_training'),
    path('api/', include('detection.api_urls')),
    path('api/chatbot/', include('chatbot.chatbot.urls')),
]

# Translatable URLs
urlpatterns += i18n_patterns(
    # Main pages
    path('', detection_views.upload_image, name='upload_image'),
    path('result/<int:pk>/', detection_views.result_page, name='result_page'),
    path('feedback/<int:pk>/', detection_views.user_feedback, name='user_feedback'),
    
    # Authentication
    path('login/', detection_views.custom_login, name='login'),
    path('logout/', detection_views.custom_logout, name='logout'),
    
    # Dashboards
    path('admin-dashboard/', detection_views.admin_dashboard, name='admin_dashboard'),
    path('user-dashboard/', detection_views.user_dashboard, name='user_dashboard'),
    
    # IoT and Farm Management
    path('register-device/', detection_views.register_iot_device, name='register_iot_device'),
    path('add-farm/', detection_views.add_farm_data, name='add_farm_data'),
    path('manage-devices/', detection_views.manage_devices, name='manage_devices'),
    
    # API endpoints for IoT
    path('api/device-status/<str:device_id>/', detection_views.device_status_api, name='device_status_api'),
    path('api/capture-image/<str:device_id>/', detection_views.capture_image_api, name='capture_image_api'),
    
    # Model and system
    path('model-status/', detection_views.model_status, name='model_status'),
    
    # About page
    path('about/', detection_views.about_page, name='about_page'),
    
    prefix_default_language=False,
)

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
