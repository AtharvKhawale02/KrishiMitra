"""
Enhanced Forms for KrishiMitra Application

Includes user authentication, IoT device registration, and monitoring forms.
"""

from django import forms
from django.contrib.auth.forms import AuthenticationForm
from django.contrib.auth.models import User


class ImageUploadForm(forms.Form):
    image = forms.ImageField(
        widget=forms.FileInput(attrs={
            'accept': 'image/*',
            'capture': 'environment',
            'class': 'block w-full text-sm text-gray-500 file:mr-4 file:py-2 file:px-4 file:rounded-full file:border-0 file:text-sm file:font-semibold file:bg-green-50 file:text-green-700 hover:file:bg-green-100'
        })
    )


class CustomLoginForm(forms.Form):
    """Custom login form with user role selection"""
    
    USER_ROLES = [
        ('farmer', 'Farmer'),
        ('admin', 'Administrator'),
    ]
    
    username = forms.CharField(
        max_length=150,
        widget=forms.TextInput(attrs={
            'class': 'form-control bg-gray-50 border border-gray-300 text-gray-900 rounded-lg focus:ring-green-500 focus:border-green-500 block w-full p-3',
            'placeholder': 'Enter your username',
            'id': 'username'
        }),
        label='Username'
    )
    
    password = forms.CharField(
        widget=forms.PasswordInput(attrs={
            'class': 'form-control bg-gray-50 border border-gray-300 text-gray-900 rounded-lg focus:ring-green-500 focus:border-green-500 block w-full p-3',
            'placeholder': 'Enter your password',
            'id': 'password'
        }),
        label='Password'
    )
    
    user_role = forms.ChoiceField(
        choices=USER_ROLES,
        widget=forms.Select(attrs={
            'class': 'form-control bg-gray-50 border border-gray-300 text-gray-900 rounded-lg focus:ring-green-500 focus:border-green-500 block w-full p-3',
            'id': 'user-role'
        }),
        label='User Type',
        initial='farmer'
    )


class IoTDeviceRegistrationForm(forms.Form):
    """Form for registering new IoT devices (ESP32 cameras)"""
    
    device_name = forms.CharField(
        max_length=100,
        widget=forms.TextInput(attrs={
            'class': 'form-control bg-gray-50 border border-gray-300 text-gray-900 rounded-lg focus:ring-green-500 focus:border-green-500 block w-full p-3',
            'placeholder': 'ESP32 Camera #1'
        }),
        label='Device Name'
    )
    
    device_id = forms.CharField(
        max_length=50,
        widget=forms.TextInput(attrs={
            'class': 'form-control bg-gray-50 border border-gray-300 text-gray-900 rounded-lg focus:ring-green-500 focus:border-green-500 block w-full p-3',
            'placeholder': 'ESP32_001'
        }),
        label='Device ID'
    )
    
    farm_location = forms.CharField(
        max_length=200,
        widget=forms.TextInput(attrs={
            'class': 'form-control bg-gray-50 border border-gray-300 text-gray-900 rounded-lg focus:ring-green-500 focus:border-green-500 block w-full p-3',
            'placeholder': 'Field A, Sector 1'
        }),
        label='Farm Location'
    )
    
    camera_url = forms.URLField(
        widget=forms.URLInput(attrs={
            'class': 'form-control bg-gray-50 border border-gray-300 text-gray-900 rounded-lg focus:ring-green-500 focus:border-green-500 block w-full p-3',
            'placeholder': 'http://192.168.1.100/capture'
        }),
        label='Camera URL'
    )


class FarmDataForm(forms.Form):
    """Form for adding farm monitoring data"""
    
    SOIL_TYPES = [
        ('clay', 'Clay'),
        ('sandy', 'Sandy'),
        ('loamy', 'Loamy'),
        ('silt', 'Silt'),
        ('peat', 'Peat'),
        ('chalk', 'Chalk'),
    ]
    
    IRRIGATION_TYPES = [
        ('drip', 'Drip Irrigation'),
        ('sprinkler', 'Sprinkler'),
        ('flood', 'Flood Irrigation'),
        ('furrow', 'Furrow Irrigation'),
        ('rain_fed', 'Rain Fed'),
    ]
    
    crop_type = forms.CharField(
        max_length=100,
        widget=forms.TextInput(attrs={
            'class': 'form-control bg-gray-50 border border-gray-300 text-gray-900 rounded-lg focus:ring-green-500 focus:border-green-500 block w-full p-3',
            'placeholder': 'Tomato, Potato, etc.'
        }),
        label='Crop Type'
    )
    
    area_size = forms.DecimalField(
        max_digits=10,
        decimal_places=2,
        widget=forms.NumberInput(attrs={
            'class': 'form-control bg-gray-50 border border-gray-300 text-gray-900 rounded-lg focus:ring-green-500 focus:border-green-500 block w-full p-3',
            'placeholder': 'Area in acres'
        }),
        label='Area Size (Acres)'
    )
    
    planting_date = forms.DateField(
        widget=forms.DateInput(attrs={
            'class': 'form-control bg-gray-50 border border-gray-300 text-gray-900 rounded-lg focus:ring-green-500 focus:border-green-500 block w-full p-3',
            'type': 'date'
        }),
        label='Planting Date'
    )
    
    expected_harvest = forms.DateField(
        widget=forms.DateInput(attrs={
            'class': 'form-control bg-gray-50 border border-gray-300 text-gray-900 rounded-lg focus:ring-green-500 focus:border-green-500 block w-full p-3',
            'type': 'date'
        }),
        label='Expected Harvest Date'
    )
    
    soil_type = forms.ChoiceField(
        choices=SOIL_TYPES,
        widget=forms.Select(attrs={
            'class': 'form-control bg-gray-50 border border-gray-300 text-gray-900 rounded-lg focus:ring-green-500 focus:border-green-500 block w-full p-3'
        }),
        label='Soil Type'
    )
    
    irrigation_type = forms.ChoiceField(
        choices=IRRIGATION_TYPES,
        widget=forms.Select(attrs={
            'class': 'form-control bg-gray-50 border border-gray-300 text-gray-900 rounded-lg focus:ring-green-500 focus:border-green-500 block w-full p-3'
        }),
        label='Irrigation Type'
    )
