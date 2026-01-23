from django.db import models
from django.contrib.auth.models import User


class LeafImage(models.Model):
    image = models.ImageField(upload_to='leaves/')
    result = models.CharField(max_length=100, blank=True, null=True)
    confidence = models.FloatField(default=0.0)
    created_at = models.DateTimeField(auto_now_add=True)
    
    # User and IoT device associations
    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True, blank=True)
    iot_device = models.ForeignKey('IoTDevice', on_delete=models.SET_NULL, null=True, blank=True)
    
    # User feedback fields
    user_corrected_label = models.CharField(max_length=100, blank=True, null=True)
    feedback_provided = models.BooleanField(default=False)
    contributed_to_training = models.BooleanField(default=False)
    
    # Enhanced classification fields
    disease_severity = models.CharField(max_length=50, default='unknown')  # mild, moderate, severe
    affected_area_percentage = models.FloatField(default=0.0)
    
    # Disease spot detection fields
    zoomed_image = models.ImageField(upload_to='leaves/zoomed/', blank=True, null=True)
    annotated_image = models.ImageField(upload_to='leaves/annotated/', blank=True, null=True)
    spot_detection_data = models.JSONField(blank=True, null=True)  # Store spot coordinates and metadata
    
    # Unknown/new disease detection
    is_unknown_disease = models.BooleanField(default=False)
    requires_expert_consultation = models.BooleanField(default=False)
    
    def __str__(self):
        return f"LeafImage {self.id} - {self.result}"


class IoTDevice(models.Model):
    """ESP32 Camera device model for real-time monitoring"""
    
    STATUS_CHOICES = [
        ('active', 'Active'),
        ('inactive', 'Inactive'),
        ('maintenance', 'Under Maintenance'),
        ('error', 'Error'),
    ]
    
    device_name = models.CharField(max_length=100)
    device_id = models.CharField(max_length=50, unique=True)
    owner = models.ForeignKey(User, on_delete=models.CASCADE)
    farm_location = models.CharField(max_length=200)
    camera_url = models.URLField()
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='active')
    
    # Technical specifications
    last_seen = models.DateTimeField(auto_now=True)
    battery_level = models.IntegerField(default=100)  # Percentage
    signal_strength = models.IntegerField(default=100)  # Percentage
    
    # Monitoring configuration
    capture_interval = models.IntegerField(default=3600)  # Seconds between captures
    auto_analysis = models.BooleanField(default=True)
    
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    def __str__(self):
        return f"{self.device_name} ({self.device_id})"


class FarmData(models.Model):
    """Farm information and monitoring data"""
    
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
    
    farmer = models.ForeignKey(User, on_delete=models.CASCADE)
    crop_type = models.CharField(max_length=100)
    area_size = models.DecimalField(max_digits=10, decimal_places=2)  # in acres
    planting_date = models.DateField()
    expected_harvest = models.DateField()
    soil_type = models.CharField(max_length=20, choices=SOIL_TYPES)
    irrigation_type = models.CharField(max_length=20, choices=IRRIGATION_TYPES)
    
    # Monitoring data
    total_disease_detections = models.IntegerField(default=0)
    healthy_percentage = models.FloatField(default=100.0)
    last_monitoring_date = models.DateTimeField(null=True, blank=True)
    
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    def __str__(self):
        return f"{self.farmer.username}'s {self.crop_type} Farm"


class UserProfile(models.Model):
    """Extended user profile for farmers and admins"""
    
    USER_TYPES = [
        ('farmer', 'Farmer'),
        ('admin', 'Administrator'),
    ]
    
    user = models.OneToOneField(User, on_delete=models.CASCADE)
    user_type = models.CharField(max_length=20, choices=USER_TYPES, default='farmer')
    
    # Farmer-specific fields
    farm_name = models.CharField(max_length=100, blank=True)
    location = models.CharField(max_length=200, blank=True)
    phone_number = models.CharField(max_length=15, blank=True)
    total_farm_area = models.DecimalField(max_digits=10, decimal_places=2, default=0.0)
    
    # Preferences
    receive_alerts = models.BooleanField(default=True)
    preferred_language = models.CharField(max_length=10, default='en')
    
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    def __str__(self):
        return f"{self.user.username} ({self.user_type})"


class DiseaseAlert(models.Model):
    """Alert system for disease detection"""
    
    SEVERITY_LEVELS = [
        ('low', 'Low'),
        ('medium', 'Medium'),
        ('high', 'High'),
        ('critical', 'Critical'),
    ]
    
    farmer = models.ForeignKey(User, on_delete=models.CASCADE)
    leaf_image = models.ForeignKey(LeafImage, on_delete=models.CASCADE)
    iot_device = models.ForeignKey(IoTDevice, on_delete=models.CASCADE, null=True, blank=True)
    
    disease_name = models.CharField(max_length=100)
    severity = models.CharField(max_length=20, choices=SEVERITY_LEVELS)
    confidence_score = models.FloatField()
    
    # Alert details
    message = models.TextField()
    is_read = models.BooleanField(default=False)
    action_taken = models.BooleanField(default=False)
    
    created_at = models.DateTimeField(auto_now_add=True)
    
    def __str__(self):
        return f"Alert: {self.disease_name} - {self.severity}"
