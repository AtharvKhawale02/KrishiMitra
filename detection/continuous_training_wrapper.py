"""
Lightweight wrapper for continuous training to avoid TensorFlow loading issues
"""

import logging

logger = logging.getLogger(__name__)


class ContinuousTrainingSystemWrapper:
    """
    Lightweight wrapper that delays actual training system loading
    """
    
    def __init__(self):
        self._training_system = None
        self._initialized = False
    
    def _lazy_init(self):
        """Initialize the actual training system when first needed"""
        if not self._initialized:
            try:
                from .continuous_training import ContinuousTrainingSystem
                self._training_system = ContinuousTrainingSystem()
                logger.info("Continuous training system loaded successfully")
            except Exception as e:
                logger.warning(f"Failed to load continuous training system: {e}")
                self._training_system = None
            self._initialized = True
        return self._training_system is not None
    
    def add_user_image_for_training(self, image_path, disease_class=None, user_id='anonymous'):
        """Add image for training with lazy initialization"""
        if not self._lazy_init():
            return {
                'status': 'error',
                'message': 'Training system not available'
            }
        
        return self._training_system.add_user_image_for_training(
            image_path=image_path,
            disease_class=disease_class,
            user_id=user_id
        )
    
    def get_current_model_accuracy(self):
        """Get model accuracy with lazy initialization"""
        if not self._lazy_init():
            return {
                'status': 'error',
                'message': 'Training system not available'
            }
        
        return self._training_system.get_current_model_accuracy()
    
    def complete_initial_training(self):
        """Complete initial training with lazy initialization"""
        if not self._lazy_init():
            return {
                'status': 'error',
                'message': 'Training system not available'
            }
        
        return self._training_system.complete_initial_training()
    
    def force_model_evaluation(self):
        """Force model evaluation with lazy initialization"""
        if not self._lazy_init():
            return {
                'status': 'error',
                'message': 'Training system not available'
            }
        
        return self._training_system.force_model_evaluation()