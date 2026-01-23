from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
import os
import tempfile
from .ml_model import predict_leaf
from .recommendations import get_remedy

# Import new DiseasePredictor
try:
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).parent.parent / 'ml_models'))
    from predictor import predict_disease
    PREDICTOR_AVAILABLE = True
except ImportError:
    PREDICTOR_AVAILABLE = False


@api_view(['POST'])
def predict_api(request):
    """
    API endpoint for leaf disease prediction.
    Accepts multipart image upload and returns JSON with prediction results.
    """
    if 'image' not in request.FILES:
        return Response(
            {'error': 'No image file provided'}, 
            status=status.HTTP_400_BAD_REQUEST
        )
    
    image_file = request.FILES['image']
    
    # Validate file type
    if not image_file.content_type.startswith('image/'):
        return Response(
            {'error': 'File must be an image'}, 
            status=status.HTTP_400_BAD_REQUEST
        )
    
    try:
        # Save image temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
            for chunk in image_file.chunks():
                tmp_file.write(chunk)
            tmp_file_path = tmp_file.name
        
        # Make prediction using new predictor if available
        if PREDICTOR_AVAILABLE:
            prediction_result = predict_disease(tmp_file_path)
            label = prediction_result['predicted_class']
            confidence = prediction_result['confidence']
            disease_info = prediction_result.get('disease_info', {})
            model_used = prediction_result.get('model_used', 'unknown')
            
            # Enhanced response with disease information
            remedy = disease_info.get('treatment', get_remedy(label))
            
            response_data = {
                'label': label,
                'confidence': round(confidence, 2),
                'remedy': remedy,
                'disease_info': {
                    'description': disease_info.get('description', ''),
                    'severity': disease_info.get('severity', 'Unknown'),
                    'color': disease_info.get('color', '#6c757d')
                },
                'model_used': model_used,
                'all_probabilities': prediction_result.get('probabilities', {})
            }
        else:
            # Fallback to existing prediction
            label, confidence = predict_leaf(tmp_file_path)
            remedy = get_remedy(label)
            
            response_data = {
                'label': label,
                'confidence': round(confidence, 2),
                'remedy': remedy,
                'model_used': 'legacy'
            }
        
        # Clean up temporary file
        os.unlink(tmp_file_path)
        
        return Response(response_data)
        
    except Exception as e:
        # Clean up temporary file if it exists
        if 'tmp_file_path' in locals():
            try:
                os.unlink(tmp_file_path)
            except:
                pass
        
        return Response(
            {'error': f'Error processing image: {str(e)}'}, 
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


@api_view(['POST'])
def upload_api(request):
    """
    ESP32-compatible upload endpoint.
    Same functionality as predict_api but with a different name for future ESP32 integration.
    """
    return predict_api(request)
