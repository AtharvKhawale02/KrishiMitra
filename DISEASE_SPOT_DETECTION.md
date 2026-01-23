# Disease Spot Detection & Zoom Feature

## Overview
The KrishiMitra application now includes an advanced **Disease Spot Detection & Zoom** feature that automatically detects diseased areas on leaf images and provides zoomed-in views for better analysis.

## Features

### 1. Automatic Disease Spot Detection
- Uses computer vision techniques to identify diseased areas on leaves
- Detects multiple types of disease indicators:
  - Brown/yellow spots (common in leaf diseases)
  - Dark spots (bacterial spots, mold)
  - Chlorotic (yellowing) areas
  - Red/purple spots

### 2. Multiple Image Views
When a disease is detected, the result page now offers three different views:

#### Original View
- The uploaded image as-is
- Default view for all images

#### Highlighted View (Annotated)
- Shows the original image with disease spots highlighted
- Red bounding boxes around detected disease areas
- Labels indicating "Disease Spot"

#### Zoomed View
- Close-up view of the most significant diseased area
- Automatically crops and focuses on the disease spot
- Provides detailed view for better visual inspection

### 3. Interactive Toggle
- Easy-to-use toggle buttons to switch between views
- One-click switching between Original, Highlighted, and Zoomed views
- Smooth animations and transitions

## Technical Implementation

### New Components

#### 1. `disease_spot_detector.py`
Location: `detection/disease_spot_detector.py`

Main class: `DiseaseSpotDetector`

**Key Methods:**
- `detect_disease_spots(image_path)` - Detects diseased areas using color-based segmentation
- `create_zoomed_image(image_path, spot_info)` - Creates zoomed and annotated images
- `process_disease_image(image_path)` - Complete pipeline for detection and zoom

**Detection Strategy:**
1. Color space conversion (HSV and LAB)
2. Multi-range color masking for different disease types
3. Morphological operations for noise removal
4. Contour detection and filtering
5. Bounding box calculation

#### 2. Database Model Updates
New fields added to `LeafImage` model:
```python
zoomed_image = models.ImageField(upload_to='leaves/zoomed/', blank=True, null=True)
annotated_image = models.ImageField(upload_to='leaves/annotated/', blank=True, null=True)
spot_detection_data = models.JSONField(blank=True, null=True)
```

#### 3. View Integration
Updated `upload_image` view in `detection/views.py`:
- Automatically processes images when disease is detected (not healthy)
- Generates zoomed and annotated versions
- Stores all versions in the database

#### 4. Template Enhancements
Updated `templates/result.html`:
- Added view toggle buttons
- Multiple image containers for different views
- JavaScript functions for view switching
- Enhanced modal for full-screen image viewing

## Usage

### For Users
1. Upload a leaf image as usual
2. If a disease is detected, you'll see toggle buttons above the image
3. Click on:
   - **Original** - View the uploaded image
   - **Highlighted** - See where the disease is located
   - **Zoomed** - Get a close-up of the disease spot
4. Click any image to view full-screen
5. Download button saves the currently visible view

### For Developers

#### Using the Disease Spot Detector
```python
from detection.disease_spot_detector import detect_and_zoom_disease

# Process an image
result = detect_and_zoom_disease('/path/to/leaf/image.jpg')

if result:
    print(f"Zoomed image: {result['zoomed_path']}")
    print(f"Annotated image: {result['annotated_path']}")
    print(f"Spot info: {result['spot_info']}")
```

#### Accessing Detection Data
```python
from detection.models import LeafImage

# Get an analyzed image
leaf_image = LeafImage.objects.get(pk=image_id)

# Access detection data
if leaf_image.spot_detection_data:
    main_spot = leaf_image.spot_detection_data.get('main_spot')
    all_spots = leaf_image.spot_detection_data.get('all_spots')
    print(f"Main disease spot at: x={main_spot['x']}, y={main_spot['y']}")
```

## Configuration

### Adjusting Detection Sensitivity
Edit `detection/disease_spot_detector.py` and modify color ranges:

```python
# Example: Adjust brown spot detection
lower_brown = np.array([10, 40, 40])  # [Hue, Saturation, Value]
upper_brown = np.array([30, 255, 200])
```

### Zoom Factor
Change the zoom level in `create_zoomed_image()`:
```python
zoom_factor = 1.5  # Default is 1.5x (150%)
# Increase for more zoom, decrease for wider view
```

## Benefits

### For Farmers
- **Better Diagnosis**: See exactly where the disease is located
- **Early Detection**: Spot small disease areas that might be missed
- **Visual Confirmation**: Verify AI diagnosis with detailed views
- **Documentation**: Save different views for tracking disease progression

### For Experts/Agronomists
- **Detailed Analysis**: Examine disease characteristics more closely
- **Training Aid**: Use annotated images for educational purposes
- **Research**: Collect data on disease patterns and locations
- **Validation**: Verify AI predictions with visual evidence

## Performance

- **Processing Time**: 1-3 seconds per image (depending on size)
- **Storage**: Each disease image generates 3 versions:
  - Original: ~500KB - 2MB
  - Annotated: Similar to original
  - Zoomed: ~100KB - 500KB (smaller region)
  
- **Accuracy**: Detection works best with:
  - Clear, well-lit images
  - Visible disease symptoms
  - Moderate to high contrast between healthy and diseased areas

## Troubleshooting

### Disease Not Detected
If the system doesn't highlight disease spots:
1. Check image quality and lighting
2. Ensure disease symptoms are visible
3. Verify the prediction is not "Healthy"
4. Check logs for detection errors

### Performance Issues
If processing is slow:
1. Reduce image resolution before upload
2. Check OpenCV installation
3. Monitor server resources
4. Consider batch processing for multiple images

## Future Enhancements

Planned improvements:
- [ ] Multiple disease spot highlighting
- [ ] Disease severity visualization (color-coded)
- [ ] Interactive region selection by users
- [ ] Side-by-side comparison mode
- [ ] Disease progression tracking over time
- [ ] Export annotated images as PDF reports

## Dependencies

Required packages (already in requirements.txt):
- `opencv-python==4.8.1.78` - Computer vision operations
- `numpy==1.24.3` - Array operations
- `Pillow==10.1.0` - Image processing
- `Django==4.2.7` - Web framework

## Migration

To apply this feature to an existing installation:

```bash
# Navigate to project directory
cd "d:\College Project\krishi_mitra\Leaf\KrishiMitra"

# Apply migrations
python manage.py migrate detection

# Restart the server
python manage.py runserver
```

## Support

For issues or questions:
1. Check the logs in `training_logs/`
2. Verify OpenCV installation: `python -c "import cv2; print(cv2.__version__)"`
3. Test detection module: `python -c "from detection.disease_spot_detector import get_disease_spot_detector; print('OK')"`

---

**Version**: 1.0  
**Last Updated**: January 19, 2026  
**Author**: KrishiMitra Development Team
