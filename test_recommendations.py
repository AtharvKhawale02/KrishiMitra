"""
Test script for recommendation system
"""
from detection.recommendations import get_disease_recommendation
import json

# Test cases with different disease name formats
test_cases = [
    'Tomato___Early_blight',
    'Tomato_healthy',
    'Pepper__bell___Bacterial_spot',
    'Potato___Late_blight',
    'Tomato__Target_Spot',
    'Tomato__Tomato_YellowLeaf__Curl_Virus',
]

print("=" * 80)
print("TESTING RECOMMENDATION SYSTEM")
print("=" * 80)

for disease_name in test_cases:
    print(f"\n{'='*80}")
    print(f"Testing: {disease_name}")
    print(f"{'='*80}")
    
    recommendation = get_disease_recommendation(disease_name)
    
    if recommendation.get('has_recommendation'):
        print(f"✅ Status: {recommendation['status']}")
        print(f"🌱 Plant: {recommendation['plant']}")
        print(f"🦠 Disease (EN): {recommendation['disease_en']}")
        print(f"🦠 Disease (HI): {recommendation['disease_hi']}")
        print(f"📋 Reasons: {recommendation['reasons']}")
        print(f"🩺 Symptoms: {recommendation['symptoms']}")
        print(f"💊 Chemical: {recommendation['chemical_pesticide']}")
        print(f"🌿 Organic: {recommendation['organic_remedy']}")
        print(f"🎯 Long-term: {recommendation['long_term_solution']}")
    else:
        print(f"❌ Status: {recommendation['status']}")
        print(f"⚠️ Message: {recommendation['message']}")

print(f"\n{'='*80}")
print("TESTING COMPLETE")
print("=" * 80)
