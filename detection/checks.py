import os
import logging
from django.core.checks import Warning, register, Tags

logger = logging.getLogger(__name__)


@register(Tags.compatibility)
def check_ml_dependencies(app_configs, **kwargs):
    """
    Django system check to verify ML dependencies and model availability.
    """
    warnings = []
    
    # Check TensorFlow availability (lazy loading to avoid startup delays)
    tf = None
    try:
        import tensorflow as tf_module
        tf = tf_module
        tf_version = tf.__version__
        logger.info(f"✅ TensorFlow {tf_version} is available")
    except ImportError:
        warning = Warning(
            "TensorFlow is not installed. The application will use a dummy predictor.",
            hint="Install TensorFlow with: pip install tensorflow==2.12.0",
            id="detection.W001",
        )
        warnings.append(warning)
        logger.warning("⚠️ TensorFlow is not available - using dummy predictor")
        return warnings
    
    # Check model availability using the same logic as ml_model.py
    try:
        from .ml_model import load_model
        model = load_model()
        if model is not None:
            logger.info(f"✅ Hybrid ML model loaded successfully")
            logger.info(f"   Model input shape: {model.input_shape}")
            logger.info(f"   Model output shape: {model.output_shape}")
        else:
            logger.info("✅ Using intelligent dummy predictor (no trained model found)")
    except Exception as e:
        warning = Warning(
            f"Model loading system error: {str(e)}",
            hint="Check ml_model.py configuration and trained_models directory",
            id="detection.W003",
        )
        warnings.append(warning)
        logger.error(f"❌ Model loading system error: {str(e)}")
    
    return warnings
