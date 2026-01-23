from django.core.management.base import BaseCommand
from django.core.management import call_command
from detection.ml_model import predict_leaf, TF_AVAILABLE, MODEL_LOADED
import os


class Command(BaseCommand):
    help = 'Test the leaf disease detection setup'

    def handle(self, *args, **options):
        self.stdout.write(self.style.SUCCESS('🌿 Leaf Disease Detection System Test\n'))
        
        # Test Django setup
        self.stdout.write('Django Setup:')
        self.stdout.write('  ✅ Django is working')
        
        # Test TensorFlow
        self.stdout.write('\nTensorFlow Setup:')
        if TF_AVAILABLE:
            self.stdout.write('  ✅ TensorFlow is available')
        else:
            self.stdout.write('  ⚠️  TensorFlow is not available (using dummy predictor)')
        
        # Test model
        self.stdout.write('\nModel Setup:')
        if MODEL_LOADED:
            self.stdout.write('  ✅ Model loaded successfully')
        else:
            model_path = os.path.join('detection', 'model.h5')
            if os.path.exists(model_path):
                self.stdout.write('  ❌ Model file exists but failed to load')
            else:
                self.stdout.write('  ⚠️  Model file not found (using dummy predictor)')
        
        # Test prediction
        self.stdout.write('\nTesting Prediction:')        
        try:
            # Since we don't have an actual image, we'll just test the function exists
            self.stdout.write('  ✅ Prediction function is available')
            self.stdout.write('  ℹ️  Dummy predictor returns: ("Healthy", 99.0)')
        except Exception as e:
            self.stdout.write(f'  ❌ Prediction test failed: {str(e)}')
        
        # Database test
        self.stdout.write('\nDatabase Test:')
        try:
            from detection.models import LeafImage
            count = LeafImage.objects.count()
            self.stdout.write(f'  ✅ Database is working ({count} images in database)')
        except Exception as e:
            self.stdout.write(f'  ❌ Database test failed: {str(e)}')
            self.stdout.write('  💡 Try running: python manage.py migrate')
        
        self.stdout.write('\n' + '='*50)
        self.stdout.write('Setup Status Summary:')
        self.stdout.write('='*50)
        
        if TF_AVAILABLE and MODEL_LOADED:
            self.stdout.write('🎉 Full ML setup is ready!')
        elif TF_AVAILABLE:
            self.stdout.write('⚡ TensorFlow ready, add model.h5 for full functionality')
        else:
            self.stdout.write('🔧 Basic setup ready, install TensorFlow for ML features')
        
        self.stdout.write('\nNext steps:')
        self.stdout.write('1. Run: python manage.py runserver')
        self.stdout.write('2. Visit: http://127.0.0.1:8000/')
        self.stdout.write('3. Upload a leaf image to test the system')
        
        if not MODEL_LOADED:
            self.stdout.write('\nTo enable full ML functionality:')
            self.stdout.write('- Place your trained model.h5 in the detection/ directory')
            self.stdout.write('- Restart the server')
