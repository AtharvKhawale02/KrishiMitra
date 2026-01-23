# Unknown Disease Detection & Expert Consultation Feature

## Overview
KrishiMitra now automatically detects when a leaf disease is not clearly identified in the dataset and provides guidance to consult with agricultural experts.

## How It Works

### Confidence-Based Detection

The system uses AI prediction confidence to determine if a disease is unknown or uncertain:

1. **Unknown Disease (< 60% confidence)**
   - Disease pattern not in dataset
   - Shows purple "Unknown Disease Pattern" warning
   - Suggests possible causes (new variant, multiple diseases, stress, etc.)
   - Strongly recommends expert consultation

2. **Expert Consultation Recommended (60-75% confidence)**
   - Moderate confidence prediction
   - Shows yellow warning banner
   - Suggests consulting expert to confirm diagnosis

3. **High Confidence (> 75% confidence)**
   - Normal diagnosis display
   - No additional warnings

### Visual Indicators

#### Unknown Disease Warning (< 60% confidence)
- **Purple banner** at top of diagnosis section
- Lists possible causes:
  - New or rare disease variant
  - Combination of multiple diseases
  - Environmental stress symptoms
  - Nutrient deficiency mimicking disease
- Action buttons:
  - "Contact Expert" - Jump to expert contact section
  - "Upload Another Image" - Try with different photo

#### Expert Consultation Warning (60-75% confidence)
- **Yellow banner** above diagnosis
- Moderate confidence message
- "Find Expert" button

### Expert Contact Section

When unknown/uncertain disease is detected, a comprehensive expert contact section appears with:

#### Government Extension Services
- **Kisan Call Center**: 1800-180-1551
- Website: farmer.gov.in
- Free agricultural advisory services

#### Plant Pathology Labs
- Visit nearest Agricultural University
- Professional lab testing available

#### Consultation Preparation Checklist
Information to prepare before contacting expert:
- Crop type and variety planted
- When symptoms first appeared
- Weather conditions in recent weeks
- Recent fertilizer/pesticide applications
- Irrigation practices
- Affected area size (percentage)
- Photos of affected and healthy plants
- This AI analysis report

#### Quick Actions
- **Print This Report** - Print for expert
- **Download Images** - Save for sharing

## Database Fields

New fields added to `LeafImage` model:

```python
is_unknown_disease = models.BooleanField(default=False)
requires_expert_consultation = models.BooleanField(default=False)
```

## Implementation Details

### Detection Logic (in views.py)

```python
# Check if disease is unknown or requires expert consultation
if confidence < 60.0:
    leaf_image.is_unknown_disease = True
    leaf_image.requires_expert_consultation = True
elif confidence < 75.0 and label.lower() != 'healthy':
    leaf_image.requires_expert_consultation = True
```

### Template Display (in result.html)

```html
{% if leaf_image.is_unknown_disease %}
    <!-- Show unknown disease warning -->
{% elif leaf_image.requires_expert_consultation %}
    <!-- Show expert consultation recommendation -->
{% endif %}
```

## Benefits

### For Farmers
- **Safety**: Don't rely on uncertain AI predictions
- **Guidance**: Clear path to get professional help
- **Resources**: Direct contact information for experts
- **Preparation**: Checklist to maximize expert consultation value

### For Agricultural System
- **Accuracy**: Prevents misdiagnosis from low-confidence predictions
- **Transparency**: Honest about AI limitations
- **Support**: Connects farmers with human experts when needed
- **Trust**: Builds confidence through honesty

## User Experience

### Before (without feature)
- Farmer sees low confidence prediction
- Might trust incorrect diagnosis
- No guidance on what to do
- Could apply wrong treatment

### After (with feature)
- Clear warning: "Unknown Disease Pattern"
- Explanation of uncertainty
- Direct path to expert help
- Contact information provided
- Preparation checklist included

## Migration

Migration `0005_leafimage_is_unknown_disease_and_more.py` adds:
- `is_unknown_disease` field
- `requires_expert_consultation` field

Applied automatically when you run:
```bash
python manage.py migrate
```

## Configuration

### Adjusting Confidence Thresholds

Edit [detection/views.py](detection/views.py#L350-L362):

```python
# Current thresholds
if confidence < 60.0:  # Unknown disease
    leaf_image.is_unknown_disease = True
elif confidence < 75.0:  # Moderate confidence
    leaf_image.requires_expert_consultation = True
```

Recommended ranges:
- **Unknown**: < 50-65%
- **Expert recommended**: 50-80%
- **High confidence**: > 80%

## Future Enhancements

- [ ] Collect expert feedback on uncertain cases
- [ ] Link to local expert database by region
- [ ] WhatsApp/SMS integration for expert contact
- [ ] Track accuracy improvement from expert confirmations
- [ ] Add video consultation booking
- [ ] Multi-language expert contact info

## Testing

Upload images with:
1. **Clear disease symptoms** → High confidence, no warning
2. **Unclear/ambiguous symptoms** → Moderate confidence, yellow warning
3. **Unknown patterns** → Low confidence, purple unknown warning

## Support Resources

### For Farmers
- Kisan Call Center: **1800-180-1551** (toll-free)
- farmer.gov.in
- Local Agricultural University
- District Agricultural Office

### For Developers
- Check confidence thresholds in views.py
- Customize expert contact info in result.html
- Monitor `is_unknown_disease` field in admin panel

---

**Version**: 1.0  
**Last Updated**: January 19, 2026  
**Feature**: Unknown Disease Detection & Expert Consultation
