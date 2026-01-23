"""
Test script for Disease Spot Detection feature
Run this to verify the disease spot detection is working correctly.
"""

import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Setup Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'leafdisease.settings')

import django
django.setup()

from detection.disease_spot_detector import DiseaseSpotDetector, detect_and_zoom_disease
import cv2

def test_detector_import():
    """Test if the detector can be imported"""
    print("✓ Testing detector import...")
    try:
        detector = DiseaseSpotDetector()
        print("  ✓ DiseaseSpotDetector imported successfully")
        return True
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False

def test_opencv():
    """Test if OpenCV is available"""
    print("\n✓ Testing OpenCV installation...")
    try:
        print(f"  ✓ OpenCV version: {cv2.__version__}")
        return True
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False

def test_detection_on_sample():
    """Test detection on a sample image if available"""
    print("\n✓ Testing disease spot detection...")
    
    # Look for sample images
    sample_paths = [
        'media/leaves/',
        'PlantVillage/Tomato_Early_blight/',
        'PlantVillage/Tomato_Late_blight/',
        'datasets/plantvillage_organized/'
    ]
    
    sample_image = None
    for path in sample_paths:
        full_path = project_root / path
        if full_path.exists():
            # Find first jpg or png file
            for ext in ['*.jpg', '*.jpeg', '*.png']:
                images = list(full_path.glob(ext))
                if images:
                    sample_image = str(images[0])
                    break
            if sample_image:
                break
    
    if not sample_image:
        print("  ⚠ No sample images found, skipping detection test")
        print("  Upload an image through the web interface to test")
        return True
    
    try:
        print(f"  Testing with: {Path(sample_image).name}")
        result = detect_and_zoom_disease(sample_image)
        
        if result:
            print("  ✓ Detection completed successfully")
            print(f"    - Spots found: {result['spot_info']['spots_found']}")
            if result['spot_info']['spots_found']:
                main_spot = result['spot_info']['main_spot']
                print(f"    - Main spot: {main_spot['width']}x{main_spot['height']} pixels")
                print(f"    - Total spots detected: {len(result['spot_info']['all_spots'])}")
            print(f"    - Zoomed image: {Path(result['zoomed_path']).name}")
            print(f"    - Annotated image: {Path(result['annotated_path']).name}")
            return True
        else:
            print("  ✗ Detection returned None")
            return False
            
    except Exception as e:
        print(f"  ✗ Error during detection: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_model_fields():
    """Test if LeafImage model has new fields"""
    print("\n✓ Testing database model...")
    try:
        from detection.models import LeafImage
        
        # Check if fields exist
        test_instance = LeafImage()
        assert hasattr(test_instance, 'zoomed_image'), "Missing zoomed_image field"
        assert hasattr(test_instance, 'annotated_image'), "Missing annotated_image field"
        assert hasattr(test_instance, 'spot_detection_data'), "Missing spot_detection_data field"
        
        print("  ✓ All model fields present:")
        print("    - zoomed_image")
        print("    - annotated_image")
        print("    - spot_detection_data")
        return True
        
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False

def main():
    """Run all tests"""
    print("=" * 60)
    print("Disease Spot Detection - System Test")
    print("=" * 60)
    
    results = []
    
    # Run tests
    results.append(("Import Test", test_detector_import()))
    results.append(("OpenCV Test", test_opencv()))
    results.append(("Model Fields Test", test_model_fields()))
    results.append(("Detection Test", test_detection_on_sample()))
    
    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status} - {name}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n✓ All tests passed! Disease spot detection is ready to use.")
        print("\nNext steps:")
        print("1. Start the server: python manage.py runserver")
        print("2. Upload a diseased leaf image")
        print("3. Check the result page for zoom and annotation views")
    else:
        print("\n⚠ Some tests failed. Please check the errors above.")
    
    print("=" * 60)

if __name__ == "__main__":
    main()
