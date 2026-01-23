"""
Disease Recommendation and Treatment System
Provides remedies, pesticides, and long-term solutions for detected plant diseases
"""

import pandas as pd
import os
from pathlib import Path

# Get the base directory
BASE_DIR = Path(__file__).resolve().parent.parent

# CSV file path
CSV_FILE = os.path.join(BASE_DIR, 'Recommendation_Remedy', 'Recommendation_System.csv')

class RecommendationSystem:
    """Recommendation system for plant disease treatments"""
    
    def __init__(self):
        """Initialize the recommendation system"""
        self.df = None
        self.load_data()
    
    def load_data(self):
        """Load recommendation data from CSV"""
        try:
            if os.path.exists(CSV_FILE):
                self.df = pd.read_csv(CSV_FILE)
                print(f"✅ Loaded {len(self.df)} disease recommendations")
            else:
                print(f"⚠️ Recommendation CSV not found at {CSV_FILE}")
                self.df = None
        except Exception as e:
            print(f"❌ Error loading recommendations: {str(e)}")
            self.df = None
    
    def normalize_disease_name(self, disease_name):
        """
        Normalize disease name for matching
        Handles variations like:
        - Tomato___Early_blight -> Tomato Early Blight
        - tomato_early_blight -> Tomato Early Blight
        - Pepper__bell___Bacterial_spot -> Pepper Bacterial Spot
        """
        if not disease_name:
            return ""
        
        # Replace underscores with spaces
        normalized = disease_name.replace('___', ' ').replace('__', ' ').replace('_', ' ')
        
        # Remove extra spaces
        normalized = ' '.join(normalized.split())
        
        # Handle special cases
        if 'pepper bell' in normalized.lower():
            normalized = normalized.replace('pepper bell', 'Pepper')
            normalized = normalized.replace('Pepper bell', 'Pepper')
        
        # Clean up common patterns
        normalized = normalized.replace('Tomato YellowLeaf Curl Virus', 'Tomato Yellow Leaf Curl Virus')
        normalized = normalized.replace('Tomato mosaic virus', 'Tomato Mosaic Virus')
        
        return normalized.strip()
    
    def get_recommendation(self, disease_name):
        """
        Get treatment recommendations for a disease
        
        Args:
            disease_name: Name of the detected disease
            
        Returns:
            dict: Recommendation details or error message
        """
        if self.df is None:
            return {
                "status": "error",
                "message": "Recommendation system not available",
                "has_recommendation": False
            }
        
        # Normalize the disease name
        normalized_name = self.normalize_disease_name(disease_name)
        
        # Try exact match first
        match = self.df[
            self.df["Disease Name (English)"]
            .str.lower()
            .str.strip()
            == normalized_name.lower().strip()
        ]
        
        # If no exact match, try partial matching
        if match.empty:
            # Try matching just the disease part (after plant name)
            parts = normalized_name.split()
            if len(parts) > 1:
                disease_only = ' '.join(parts[1:])  # Remove plant name
                match = self.df[
                    self.df["Disease Name (English)"]
                    .str.lower()
                    .str.contains(disease_only.lower(), na=False)
                ]
        
        if match.empty:
            return {
                "status": "not_found",
                "message": f"No recommendation available for '{normalized_name}'",
                "has_recommendation": False,
                "disease_name": normalized_name
            }
        
        # Get the first match
        row = match.iloc[0]
        
        return {
            "status": "success",
            "has_recommendation": True,
            "plant": row["Plant Name"],
            "disease_en": row["Disease Name (English)"],
            "disease_hi": row["Disease Name (Hindi)"],
            "disease_mr": row["Disease Name (Marathi)"],
            "reasons": row["Reasons of Disease"],
            "symptoms": row["Symptoms of Disease"],
            "chemical_pesticide": row["Chemical Pesticide (Name & Dosage)"],
            "organic_remedy": row["Organic / Natural Remedy"],
            "long_term_solution": row["Long-Term Solution"]
        }
    
    def get_all_diseases_for_plant(self, plant_name):
        """Get all diseases for a specific plant"""
        if self.df is None:
            return []
        
        matches = self.df[
            self.df["Plant Name"]
            .str.lower()
            .str.strip()
            == plant_name.lower().strip()
        ]
        
        return matches.to_dict('records') if not matches.empty else []
    
    def get_available_plants(self):
        """Get list of all plants in the database"""
        if self.df is None:
            return []
        
        return sorted(self.df["Plant Name"].unique().tolist())


# Global instance
_recommendation_system = None

def get_recommendation_system():
    """Get or create global recommendation system instance"""
    global _recommendation_system
    if _recommendation_system is None:
        _recommendation_system = RecommendationSystem()
    return _recommendation_system


def get_disease_recommendation(disease_name):
    """
    Convenience function to get recommendation for a disease
    
    Args:
        disease_name: Name of the detected disease
        
    Returns:
        dict: Recommendation details
    """
    system = get_recommendation_system()
    return system.get_recommendation(disease_name)


# Legacy function for backward compatibility
def get_remedy(disease_label):
    """
    Get treatment recommendation for a specific disease (legacy function)
    
    Args:
        disease_label (str): The disease label
        
    Returns:
        str: Treatment recommendation
    """
    recommendation = get_disease_recommendation(disease_label)
    
    if recommendation.get("has_recommendation"):
        return f"{recommendation.get('organic_remedy', 'No remedy available')}"
    else:
        return "Unknown disease. Please consult with a plant pathologist or agricultural extension service for proper diagnosis and treatment."
