from django.shortcuts import render, redirect, get_object_or_404
from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.conf import settings
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
import os
import json
import logging
from .forms import ImageUploadForm, CustomLoginForm, IoTDeviceRegistrationForm, FarmDataForm
from .models import UserProfile, IoTDevice, FarmData, DiseaseAlert

logger = logging.getLogger(__name__)
from .models import LeafImage
from .ml_model import predict_leaf
from .recommendations import get_remedy, get_disease_recommendation
from .data_preprocessing import PlantVillageDataManager

# Import new DiseasePredictor
try:
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).parent.parent / 'ml_models'))
    from predictor import get_disease_predictor, predict_disease
    PREDICTOR_AVAILABLE = True
    logger.info("✅ New DiseasePredictor imported successfully")
except ImportError as e:
    PREDICTOR_AVAILABLE = False
    logger.warning(f"⚠️ DiseasePredictor not available: {e}")
    logger.info("Will use existing ml_model.py for predictions")


def custom_login(request):
    """
    Custom login view with user role selection (farmer/admin).
    
    Features:
    - Role-based authentication
    - Admin and farmer user types
    - Demo credentials for testing
    - Redirect to appropriate dashboard
    """
    logger.info(f"Login view accessed: {request.method}")
    
    if request.method == 'POST':
        logger.info(f"POST data received: {request.POST}")
        logger.info(f"CSRF token in POST: {request.POST.get('csrfmiddlewaretoken', 'NOT FOUND')}")
        logger.info(f"CSRF token in COOKIES: {request.COOKIES.get('csrftoken', 'NOT FOUND')}")
        form = CustomLoginForm(request.POST)
        logger.info(f"Form created, is_valid: {form.is_valid()}")
        
        if not form.is_valid():
            logger.error(f"Form validation failed: {form.errors}")
            logger.error(f"Form data: {form.data}")
        
        if form.is_valid():
            username = form.cleaned_data['username']
            password = form.cleaned_data['password']
            user_role = form.cleaned_data['user_role']
            
            logger.info(f"Attempting to authenticate user: {username} with role: {user_role}")
            
            # Authenticate user
            user = authenticate(request, username=username, password=password)
            logger.info(f"Authentication result: {user}")
            
            if user is not None:
                login(request, user)
                logger.info(f"User logged in successfully: {user}")
                
                # Create or update user profile
                profile, created = UserProfile.objects.get_or_create(
                    user=user,
                    defaults={'user_type': user_role}
                )
                logger.info(f"User profile created/updated: {profile}, created: {created}")
                
                if not created and profile.user_type != user_role:
                    profile.user_type = user_role
                    profile.save()
                
                # Redirect based on user role
                if user_role == 'admin' or user.is_superuser:
                    messages.success(request, f'Welcome Admin {user.first_name or user.username}! 👨‍💼')
                    logger.info("Redirecting to admin dashboard")
                    return redirect('admin_dashboard')
                else:
                    messages.success(request, f'Welcome {user.first_name or user.username}! 👨‍🌾')
                    logger.info("Redirecting to user dashboard")
                    return redirect('user_dashboard')
            else:
                logger.warning(f"Authentication failed for user: {username}")
                messages.error(request, 'Invalid username or password. Please try again.')
        else:
            logger.error(f"Form validation failed: {form.errors}")
    else:
        form = CustomLoginForm()
        logger.info("GET request - rendering empty form")
    
    return render(request, 'login.html', {'form': form})


def custom_logout(request):
    """
    Custom logout view with success message.
    """
    logout(request)
    messages.success(request, 'You have been successfully logged out. Come back soon! 👋')
    return redirect('upload_image')


def csrf_failure(request, reason=""):
    """
    Custom CSRF failure view that redirects to a fresh page.
    """
    logger.warning(f"CSRF failure for user {request.user}: {reason}")
    messages.error(
        request, 
        'Security token expired. Please try again with a fresh page.'
    )
    # Redirect to the same page to get a fresh CSRF token
    return redirect(request.META.get('HTTP_REFERER', 'upload_image'))


@login_required
def user_dashboard(request):
    """
    Farmer dashboard with IoT monitoring and farm analytics.
    
    Features:
    - Real-time IoT device monitoring
    - Farm health analytics
    - Disease detection history
    - ESP32 camera feeds
    - Personal farm statistics
    """
    # Get or create user profile
    user_profile, created = UserProfile.objects.get_or_create(
        user=request.user,
        defaults={'user_type': 'farmer'}
    )
    
    # Get user's IoT devices
    user_devices = IoTDevice.objects.filter(owner=request.user, status='active')
    active_devices = user_devices.count()
    
    # Get user's farm data
    user_farms = FarmData.objects.filter(farmer=request.user)
    total_area = sum(farm.area_size for farm in user_farms) if user_farms else 0
    
    # Get user's disease alerts
    active_alerts = DiseaseAlert.objects.filter(
        farmer=request.user, 
        is_read=False
    ).count()
    
    # Get user's image analysis history (all images for now since LeafImage doesn't have user field yet)
    all_user_images = LeafImage.objects.all().order_by('-created_at')
    user_images = all_user_images[:10]  # For display
    
    # Calculate farm health (simplified) - use all images, not sliced
    healthy_images = all_user_images.filter(result='Healthy').count()
    total_images = all_user_images.count()
    farm_health = round((healthy_images / total_images * 100) if total_images > 0 else 87, 1)
    
    context = {
        'user_profile': user_profile,
        'active_devices': active_devices,
        'total_area': total_area,
        'active_alerts': active_alerts,
        'farm_health': farm_health,
        'recent_images': user_images,
        'user_devices': user_devices,
        'user_farms': user_farms,
    }
    
    return render(request, 'user_dashboard.html', context)


@login_required
def register_iot_device(request):
    """
    Register new IoT device (ESP32 camera) for farm monitoring.
    """
    if request.method == 'POST':
        form = IoTDeviceRegistrationForm(request.POST)
        if form.is_valid():
            device = form.save(commit=False)
            device.user = request.user
            device.save()
            
            messages.success(
                request, 
                f'ESP32 Camera "{device.device_name}" registered successfully! '
                f'Device ID: {device.device_id}'
            )
            return redirect('user_dashboard')
    else:
        form = IoTDeviceRegistrationForm()
    
    return render(request, 'register_device.html', {'form': form})


@login_required
def add_farm_data(request):
    """
    Add farm data for monitoring and analytics.
    """
    if request.method == 'POST':
        form = FarmDataForm(request.POST)
        if form.is_valid():
            farm_data = form.save(commit=False)
            farm_data.user = request.user
            farm_data.save()
            
            messages.success(
                request,
                f'Farm data for "{farm_data.crop_name}" added successfully!'
            )
            return redirect('user_dashboard')
    else:
        form = FarmDataForm()
    
    return render(request, 'add_farm_data.html', {'form': form})


@login_required
def manage_devices(request):
    """
    Manage user's IoT devices.
    """
    devices = IoTDevice.objects.filter(owner=request.user)
    
    context = {
        'devices': devices,
    }
    
    return render(request, 'manage_devices.html', context)


@login_required
def device_status_api(request, device_id):
    """
    API endpoint to get device status.
    """
    try:
        device = IoTDevice.objects.get(device_id=device_id, owner=request.user)
        
        # Simulate device status (in real implementation, this would query actual device)
        import random
        status = {
            'device_id': device.device_id,
            'device_name': device.device_name,
            'is_online': device.status == 'active',
            'battery_level': random.randint(60, 100),
            'signal_strength': random.randint(70, 100),
            'last_capture': device.last_seen.strftime('%Y-%m-%d %H:%M:%S') if device.last_seen else 'Never',
            'location': device.farm_location,
        }
        
        return JsonResponse({'status': 'success', 'data': status})
    
    except IoTDevice.DoesNotExist:
        return JsonResponse({'status': 'error', 'message': 'Device not found'})


@login_required  
def capture_image_api(request, device_id):
    """
    API endpoint to trigger image capture from ESP32 camera.
    """
    try:
        device = IoTDevice.objects.get(device_id=device_id, owner=request.user)
        
        if device.status != 'active':
            return JsonResponse({
                'status': 'error', 
                'message': 'Device is offline'
            })
        
        # In real implementation, this would send command to ESP32
        # For now, simulate successful capture
        import datetime
        device.last_seen = datetime.datetime.now()
        device.save()
        
        return JsonResponse({
            'status': 'success',
            'message': f'Image capture triggered for {device.device_name}',
            'capture_time': device.last_seen.strftime('%Y-%m-%d %H:%M:%S')
        })
    
    except IoTDevice.DoesNotExist:
        return JsonResponse({'status': 'error', 'message': 'Device not found'})
# Lazy import for continuous training to avoid TensorFlow loading during startup
# from .continuous_training import ContinuousTrainingSystem

def _get_training_system():
    """Get continuous training system wrapper"""
    try:
        from .continuous_training_wrapper import ContinuousTrainingSystemWrapper
        wrapper = ContinuousTrainingSystemWrapper()
        logger.info("Training system wrapper created successfully")
        return wrapper
    except Exception as e:
        logger.error(f"Error loading training wrapper: {e}")
        return None


def upload_image(request):
    """
    Handle image upload and prediction with continuous learning integration.
    
    Enhanced functionality:
    1. Save uploaded images for prediction
    2. Integrate user images into continuous training pipeline
    3. Automatic model improvement through user contributions
    4. Real-time accuracy monitoring and reporting
    """
    if request.method == 'POST':
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            # Create LeafImage instance
            leaf_image = LeafImage()
            leaf_image.image = form.cleaned_data['image']
            leaf_image.save()
            
            # Initialize continuous training system
            training_system = _get_training_system()
            
            try:
                # Make prediction using new DiseasePredictor if available
                if PREDICTOR_AVAILABLE:
                    prediction_result = predict_disease(leaf_image.image.path)
                    label = prediction_result['predicted_class']
                    confidence = prediction_result['confidence']
                    
                    # Store additional prediction info
                    leaf_image.prediction_metadata = {
                        'model_used': prediction_result['model_used'],
                        'disease_info': prediction_result.get('disease_info', {}),
                        'all_probabilities': prediction_result.get('probabilities', {})
                    }
                    
                    logger.info(f"New predictor used: {label} ({confidence:.2f}% confidence)")
                else:
                    # Fallback to existing prediction method
                    label, confidence = predict_leaf(leaf_image.image.path)
                    logger.info(f"Legacy predictor used: {label} ({confidence:.2f}% confidence)")
                
                leaf_image.result = label
                leaf_image.confidence = confidence
                
                # Check if disease is unknown or requires expert consultation
                # Low confidence indicates the disease might not be in our dataset
                if confidence < 60.0:
                    leaf_image.is_unknown_disease = True
                    leaf_image.requires_expert_consultation = True
                    logger.warning(f"Low confidence prediction ({confidence:.2f}%) - marking as unknown disease")
                elif confidence < 75.0 and label.lower() != 'healthy':
                    # Moderate confidence on disease - suggest expert consultation
                    leaf_image.requires_expert_consultation = True
                    logger.info(f"Moderate confidence prediction ({confidence:.2f}%) - suggesting expert consultation")
                
                # Process disease spot detection and create zoomed images
                try:
                    from .disease_spot_detector import detect_and_zoom_disease
                    from django.core.files import File
                    
                    # Only process if disease detected (not healthy)
                    if label.lower() != 'healthy':
                        detection_result = detect_and_zoom_disease(leaf_image.image.path)
                        
                        if detection_result:
                            # Save spot detection data
                            leaf_image.spot_detection_data = detection_result['spot_info']
                            
                            # Save zoomed image
                            if detection_result.get('zoomed_path') and os.path.exists(detection_result['zoomed_path']):
                                with open(detection_result['zoomed_path'], 'rb') as f:
                                    leaf_image.zoomed_image.save(
                                        os.path.basename(detection_result['zoomed_path']),
                                        File(f),
                                        save=False
                                    )
                            
                            # Save annotated image
                            if detection_result.get('annotated_path') and os.path.exists(detection_result['annotated_path']):
                                with open(detection_result['annotated_path'], 'rb') as f:
                                    leaf_image.annotated_image.save(
                                        os.path.basename(detection_result['annotated_path']),
                                        File(f),
                                        save=False
                                    )
                            
                            logger.info(f"Disease spot detection completed for image {leaf_image.pk}")
                        else:
                            logger.warning(f"Disease spot detection failed for image {leaf_image.pk}")
                    
                except Exception as e:
                    logger.error(f"Error in disease spot detection: {str(e)}")
                    # Continue even if spot detection fails
                
                leaf_image.save()
                
                # Add to continuous learning pipeline if high confidence and training system available
                if confidence > 80.0 and training_system is not None:
                    user_id = request.session.get('user_id', 'anonymous')
                    
                    try:
                        # Add image for continuous learning
                        training_result = training_system.add_user_image_for_training(
                            image_path=leaf_image.image.path,
                            disease_class=label,
                            user_id=user_id
                        )
                        
                        if training_result['status'] == 'success':
                            messages.success(
                                request,
                                f"Image analyzed successfully! Your image contributes to model "
                                f"improvement (Upload #{training_result['upload_count']})"
                            )
                            
                            # Check if retraining occurred
                            if training_result.get('should_retrain') and training_result.get('training_result'):
                                retraining_info = training_result['training_result']
                                if retraining_info.get('model_updated'):
                                    messages.success(
                                        request,
                                        f"🎉 Model updated! Accuracy improved by "
                                        f"{retraining_info['accuracy_improvement']:.3f} thanks to user contributions!"
                                    )
                                else:
                                    messages.info(
                                        request,
                                        "Model evaluated with new data. Continuous learning in progress!"
                                    )
                        else:
                            messages.info(
                                request,
                                "Image analyzed successfully! Saved for potential model improvement."
                            )
                    except Exception as e:
                        logger.error(f"Error in continuous training: {e}")
                        messages.success(
                            request,
                            f"Image analyzed successfully! Prediction: {label} (Confidence: {confidence:.1f}%)"
                        )
                elif confidence > 80.0:
                    # High confidence but training system not available
                    messages.success(
                        request,
                        f"Image analyzed successfully! Prediction: {label} (Confidence: {confidence:.1f}%)"
                    )
                else:
                    # Low confidence - save for expert review
                    messages.info(
                        request,
                        f"Image analyzed (confidence: {confidence:.1f}%). "
                        "Result saved for expert review and model improvement."
                    )
                
                return redirect('result_page', pk=leaf_image.pk)
                
            except Exception as e:
                messages.error(request, f"Error processing image: {str(e)}")
                leaf_image.delete()  # Clean up if prediction fails
    else:
        form = ImageUploadForm()
    
    return render(request, 'upload.html', {'form': form})


def result_page(request, pk):
    """
    Display prediction results with comprehensive treatment recommendations.
    
    Enhanced with:
    - Detailed disease information (reasons, symptoms)
    - Chemical pesticide recommendations with dosage
    - Organic/natural remedy alternatives
    - Long-term prevention solutions
    - Multi-language support (English, Hindi, Marathi)
    """
    leaf_image = get_object_or_404(LeafImage, pk=pk)
    
    # Get comprehensive recommendation from CSV database
    recommendation = get_disease_recommendation(leaf_image.result) if leaf_image.result else None
    
    # Legacy remedy for backward compatibility
    remedy = get_remedy(leaf_image.result) if leaf_image.result else "No prediction available"
    
    # Get current model performance
    training_system = _get_training_system()
    if training_system:
        accuracy_info = training_system.get_current_model_accuracy()
    else:
        accuracy_info = {'status': 'unavailable'}
    
    context = {
        'leaf_image': leaf_image,
        'remedy': remedy,  # Keep for backward compatibility
        'recommendation': recommendation,  # New comprehensive data
        'model_accuracy': accuracy_info.get('current_accuracy', 0.0) if accuracy_info['status'] == 'success' else 0.0,
        'total_updates': accuracy_info.get('total_continuous_updates', 0) if accuracy_info['status'] == 'success' else 0
    }
    
    return render(request, 'result.html', context)


def model_status(request):
    """
    Display comprehensive model status and performance metrics.
    """
    training_system = _get_training_system()
    if not training_system:
        return JsonResponse({
            'status': 'error',
            'message': 'Continuous training system not available'
        })
    
    # Get model accuracy and performance
    accuracy_info = training_system.get_current_model_accuracy()
    
    # Force evaluation if requested
    if request.GET.get('evaluate') == 'true':
        eval_result = training_system.force_model_evaluation()
        if eval_result.get('status') != 'error':
            messages.success(request, f"Model evaluated! Current accuracy: {eval_result['test_accuracy']:.4f}")
        else:
            messages.error(request, f"Evaluation failed: {eval_result['message']}")
    
    context = {
        'status': accuracy_info['status'] if accuracy_info else 'error',
        'accuracy_info': accuracy_info if accuracy_info['status'] == 'success' else None,
        'error_message': accuracy_info.get('message') if accuracy_info and accuracy_info['status'] == 'error' else None
    }
    
    return render(request, 'model_status.html', context)


def about_page(request):
    """
    Display the About Us page with team information.
    """
    return render(request, 'about.html')


@csrf_exempt
def trigger_complete_training(request):
    """
    API endpoint to trigger complete model training.
    """
    if request.method == 'POST':
        try:
            training_system = _get_training_system()
            if not training_system:
                return JsonResponse({'status': 'error', 'message': 'Training system not available'})
            
            # Run complete training
            results = training_system.complete_initial_training()
            
            if results.get('status') == 'error':
                return JsonResponse({
                    'status': 'error',
                    'message': results['message']
                })
            
            return JsonResponse({
                'status': 'success',
                'results': {
                    'test_accuracy': results['test_accuracy'],
                    'validation_accuracy': results['validation_accuracy'],
                    'epochs_trained': results['epochs_trained'],
                    'total_parameters': results['total_parameters']
                }
            })
            
        except Exception as e:
            return JsonResponse({
                'status': 'error',
                'message': str(e)
            })
    
    return JsonResponse({'status': 'error', 'message': 'POST request required'})


def user_feedback(request, pk):
    """
    Allow users to provide feedback on predictions for model improvement.
    """
    leaf_image = get_object_or_404(LeafImage, pk=pk)
    
    if request.method == 'POST':
        correct_label = request.POST.get('correct_label')
        is_correct = request.POST.get('is_correct') == 'true'
        
        if correct_label and not is_correct:
            # User provided correction
            try:
                training_system = _get_training_system()
                if not training_system:
                    messages.error(request, "Training system not available")
                    return redirect('result', image_id=pk)
                
                # Add corrected image to training pipeline
                result = training_system.add_user_image_for_training(
                    image_path=leaf_image.image.path,
                    disease_class=correct_label,
                    user_id=request.session.get('user_id', 'anonymous')
                )
                
                if result['status'] == 'success':
                    messages.success(
                        request,
                        f"Thank you for the correction! Your feedback helps improve our model. "
                        f"(Upload #{result['upload_count']})"
                    )
                    
                    # Update the image record
                    leaf_image.user_corrected_label = correct_label
                    leaf_image.save()
                    
                else:
                    messages.error(request, "Failed to process your feedback.")
                    
            except Exception as e:
                messages.error(request, f"Error processing feedback: {str(e)}")
        
        elif is_correct:
            # User confirmed prediction is correct
            try:
                training_system = _get_training_system()
                if not training_system:
                    messages.error(request, "Training system not available")
                    return redirect('result', image_id=pk)
                
                # Add confirmed correct image to training pipeline
                result = training_system.add_user_image_for_training(
                    image_path=leaf_image.image.path,
                    disease_class=leaf_image.result,
                    user_id=request.session.get('user_id', 'anonymous')
                )
                
                messages.success(
                    request,
                    "Thank you for confirming the prediction! Your feedback helps improve our model."
                )
                
            except Exception as e:
                messages.error(request, f"Error processing feedback: {str(e)}")
        
        return redirect('result_page', pk=pk)
    
    # Display feedback form
    disease_classes = ['Healthy', 'Citrus_Canker', 'Rust', 'Mosaic']
    
    context = {
        'leaf_image': leaf_image,
        'disease_classes': disease_classes
    }
    
    return render(request, 'feedback.html', context)


@login_required
def admin_dashboard(request):
    """
    Comprehensive admin dashboard with analytics and monitoring.
    
    Features:
    - Usage statistics and trends
    - Disease detection analytics 
    - Model performance metrics
    - User engagement data
    - System health monitoring
    - Interactive visualizations
    """
    from django.db.models import Count, Q
    from django.utils import timezone
    from datetime import datetime, timedelta
    import json
    
    # Get overall statistics
    total_images = LeafImage.objects.count()
    
    # Disease distribution
    disease_stats = LeafImage.objects.values('result').annotate(
        count=Count('result')
    ).order_by('-count')
    
    # Recent activity (last 30 days)
    thirty_days_ago = timezone.now() - timedelta(days=30)
    recent_images = LeafImage.objects.filter(created_at__gte=thirty_days_ago)
    recent_count = recent_images.count()
    
    # Daily usage for last 7 days
    daily_usage = []
    for i in range(7):
        date = timezone.now() - timedelta(days=i)
        day_start = date.replace(hour=0, minute=0, second=0, microsecond=0)
        day_end = date.replace(hour=23, minute=59, second=59, microsecond=999999)
        
        count = LeafImage.objects.filter(
            created_at__range=[day_start, day_end]
        ).count()
        
        daily_usage.append({
            'date': date.strftime('%Y-%m-%d'),
            'count': count,
            'day': date.strftime('%A')
        })
    
    daily_usage.reverse()  # Show chronological order
    
    # Health status distribution
    healthy_count = LeafImage.objects.filter(result='Healthy').count()
    diseased_count = total_images - healthy_count
    
    # High confidence predictions (>80%)
    high_confidence = LeafImage.objects.filter(confidence__gte=80.0).count()
    
    # Model performance metrics
    try:
        from .ml_model import MODEL_TYPE, MODEL_INSTANCE, MODEL_LOADED, get_model_info
        
        # Get detailed model information
        model_details = get_model_info()
        
        # Determine model architecture name
        if MODEL_TYPE == 'hybrid':
            architecture_name = 'Hybrid CNN + Transformer + Attention'
            model_description = 'State-of-the-art hybrid architecture combining CNN, Transformer, and Attention mechanisms for superior disease detection'
        elif MODEL_TYPE == 'baseline':
            architecture_name = 'Baseline CNN'
            model_description = 'Convolutional Neural Network for traditional deep learning classification'
        elif MODEL_TYPE == 'legacy':
            architecture_name = 'Legacy CNN Model'
            model_description = 'Original CNN model for backward compatibility'
        else:
            architecture_name = 'Intelligent Predictor'
            model_description = 'Development/testing predictor with rule-based disease detection'
        
        model_info = {
            'type': MODEL_TYPE,
            'loaded': MODEL_LOADED,
            'architecture': architecture_name,
            'description': model_description,
            'tensorflow_available': model_details.get('tensorflow_available', False),
            'hybrid_components_available': model_details.get('hybrid_components_available', False),
            'total_classes': len(model_details.get('class_names', [])),
            'model_file': 'best_hybrid.h5' if MODEL_TYPE == 'hybrid' else 'model.h5'
        }
        
        # Add detailed model specs if available
        if MODEL_LOADED and model_details.get('model_details'):
            model_specs = model_details['model_details']
            model_info['parameters'] = model_specs.get('total_parameters', 0)
            model_info['input_shape'] = model_specs.get('input_shape', 'N/A')
            model_info['output_shape'] = model_specs.get('output_shape', 'N/A')
            
    except Exception as e:
        logger.error(f"Error loading model info: {str(e)}")
        model_info = {
            'type': 'unknown',
            'loaded': False,
            'architecture': 'Error loading model info',
            'description': f'Error: {str(e)[:100]}',
            'total_classes': 0
        }
    
    # System metrics
    import psutil
    import os
    
    system_metrics = {
        'cpu_percent': psutil.cpu_percent(interval=1),
        'memory_percent': psutil.virtual_memory().percent,
        'disk_usage': psutil.disk_usage('/').percent if os.name != 'nt' else psutil.disk_usage('C:\\').percent,
        'uptime_hours': (timezone.now() - timezone.now().replace(hour=0, minute=0, second=0)).total_seconds() / 3600
    }
    
    # Prepare chart data
    disease_chart_data = {
        'labels': [stat['result'] for stat in disease_stats],
        'data': [stat['count'] for stat in disease_stats],
        'backgroundColor': [
            '#22c55e' if stat['result'] == 'Healthy' else '#ef4444' 
            for stat in disease_stats
        ]
    }
    
    daily_chart_data = {
        'labels': [day['day'][:3] for day in daily_usage],
        'data': [day['count'] for day in daily_usage]
    }
    
    # Confidence distribution
    confidence_ranges = [
        {'range': '90-100%', 'count': LeafImage.objects.filter(confidence__gte=90).count()},
        {'range': '80-90%', 'count': LeafImage.objects.filter(confidence__gte=80, confidence__lt=90).count()},
        {'range': '70-80%', 'count': LeafImage.objects.filter(confidence__gte=70, confidence__lt=80).count()},
        {'range': '<70%', 'count': LeafImage.objects.filter(confidence__lt=70).count()},
    ]
    
    context = {
        'total_images': total_images,
        'recent_count': recent_count,
        'healthy_count': healthy_count,
        'diseased_count': diseased_count,
        'high_confidence': high_confidence,
        'disease_stats': disease_stats,
        'daily_usage': daily_usage,
        'model_info': model_info,
        'system_metrics': system_metrics,
        'disease_chart_data': json.dumps(disease_chart_data),
        'daily_chart_data': json.dumps(daily_chart_data),
        'confidence_ranges': confidence_ranges,
        
        # Key metrics for quick overview
        'key_metrics': {
            'accuracy_rate': round((high_confidence / total_images * 100) if total_images > 0 else 0, 1),
            'disease_rate': round((diseased_count / total_images * 100) if total_images > 0 else 0, 1),
            'avg_daily_usage': round(recent_count / 30, 1) if recent_count > 0 else 0,
        }
    }
    
    return render(request, 'admin_dashboard.html', context)
