"""
Visual demo of recommendation system output
"""
from detection.recommendations import get_disease_recommendation

# Example disease
result = get_disease_recommendation('Tomato___Late_blight')

print('\n' + '='*80)
print('🎯 EXAMPLE OUTPUT: Tomato Late Blight Disease')
print('='*80)
print('\nThis is what farmers will see in the beautiful UI:\n')

print(f'🌱 Plant Type: {result["plant"]}')

print(f'\n📚 Disease Names (Multi-Language):')
print(f'   • English:  {result["disease_en"]}')
print(f'   • हिंदी:    {result["disease_hi"]}')
print(f'   • मराठी:    {result["disease_mr"]}')

print(f'\n📋 Causes (Orange Card):')
print(f'   {result["reasons"]}')

print(f'\n🩺 Symptoms (Yellow Card):')
print(f'   {result["symptoms"]}')

print(f'\n💊 Chemical Treatment (Red Card):')
print(f'   {result["chemical_pesticide"]}')
print(f'   ⚠️  Use responsibly with protective equipment')

print(f'\n🌿 Organic Remedy (Green Card) ✓ RECOMMENDED:')
print(f'   {result["organic_remedy"]}')
print(f'   ✓ Eco-friendly, safe for environment')

print(f'\n🎯 Long-term Prevention (Blue Card):')
print(f'   {result["long_term_solution"]}')

print('\n' + '='*80)
print('✅ Complete treatment information at farmer\'s fingertips!')
print('='*80 + '\n')
