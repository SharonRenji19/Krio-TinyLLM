"""
Medical Entity Database for the Medical TinyLM Explainer system.

This module provides access to a curated database of medical entities including:
- Diseases (e.g., diabetes, hypertension, asthma)
- Symptoms (e.g., fever, headache, fatigue)
- Medical abbreviations (e.g., BP→blood pressure, DM→diabetes mellitus)

The database is used by the Query Analyzer for entity recognition and by
property-based tests for generating test cases.

Requirements: 2.1, 2.2, 6.3
"""

import json
import os
from typing import Dict, List, Optional


class MedicalEntityDatabase:
    """
    Provides access to medical entity data for entity recognition and testing.
    
    The database contains:
    - Diseases with their aliases
    - Symptoms with their aliases
    - Medical abbreviations with their expansions
    """
    
    def __init__(self, database_path: Optional[str] = None):
        """
        Initialize the medical entity database.
        
        Args:
            database_path: Path to the JSON database file. If None, uses default location.
        """
        if database_path is None:
            # Default to medical_entities.json in the same directory as this module
            current_dir = os.path.dirname(os.path.abspath(__file__))
            database_path = os.path.join(current_dir, "medical_entities.json")
        
        self.database_path = database_path
        self._data = self._load_database()
    
    def _load_database(self) -> Dict:
        """Load the medical entity database from JSON file."""
        try:
            with open(self.database_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Medical entity database not found at {self.database_path}"
            )
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Invalid JSON in medical entity database: {e}"
            )
    
    def get_diseases(self) -> List[Dict[str, any]]:
        """
        Get all disease entities from the database.
        
        Returns:
            List of disease dictionaries with 'name', 'aliases', and 'type' fields.
        """
        return self._data.get("diseases", [])
    
    def get_symptoms(self) -> List[Dict[str, any]]:
        """
        Get all symptom entities from the database.
        
        Returns:
            List of symptom dictionaries with 'name', 'aliases', and 'type' fields.
        """
        return self._data.get("symptoms", [])
    
    def get_abbreviations(self) -> Dict[str, str]:
        """
        Get all medical abbreviations and their expansions.
        
        Returns:
            Dictionary mapping abbreviations to their full forms.
            Example: {"bp": "blood pressure", "dm": "diabetes mellitus"}
        """
        return self._data.get("abbreviations", {})
    
    def get_all_disease_names(self) -> List[str]:
        """
        Get all disease names including aliases.
        
        Returns:
            List of all disease names and their aliases (lowercase).
        """
        names = []
        for disease in self.get_diseases():
            names.append(disease["name"].lower())
            names.extend([alias.lower() for alias in disease.get("aliases", [])])
        return names
    
    def get_all_symptom_names(self) -> List[str]:
        """
        Get all symptom names including aliases.
        
        Returns:
            List of all symptom names and their aliases (lowercase).
        """
        names = []
        for symptom in self.get_symptoms():
            names.append(symptom["name"].lower())
            names.extend([alias.lower() for alias in symptom.get("aliases", [])])
        return names
    
    def expand_abbreviation(self, abbreviation: str) -> Optional[str]:
        """
        Expand a medical abbreviation to its full form.
        
        Args:
            abbreviation: The abbreviation to expand (case-insensitive).
            
        Returns:
            The expanded form, or None if abbreviation not found.
            
        Example:
            >>> db = MedicalEntityDatabase()
            >>> db.expand_abbreviation("BP")
            'blood pressure'
            >>> db.expand_abbreviation("DM")
            'diabetes mellitus'
        """
        abbrevs = self.get_abbreviations()
        return abbrevs.get(abbreviation.lower())
    
    def is_disease(self, text: str) -> bool:
        """
        Check if the given text matches a known disease.
        
        Args:
            text: Text to check (case-insensitive).
            
        Returns:
            True if text matches a disease name or alias.
        """
        return text.lower() in self.get_all_disease_names()
    
    def is_symptom(self, text: str) -> bool:
        """
        Check if the given text matches a known symptom.
        
        Args:
            text: Text to check (case-insensitive).
            
        Returns:
            True if text matches a symptom name or alias.
        """
        return text.lower() in self.get_all_symptom_names()
    
    def is_abbreviation(self, text: str) -> bool:
        """
        Check if the given text is a known medical abbreviation.
        
        Args:
            text: Text to check (case-insensitive).
            
        Returns:
            True if text is a known abbreviation.
        """
        return text.lower() in self.get_abbreviations()
    
    def get_entity_type(self, text: str) -> Optional[str]:
        """
        Determine the entity type for the given text.
        
        Args:
            text: Text to classify (case-insensitive).
            
        Returns:
            'disease', 'symptom', or None if not recognized.
        """
        if self.is_disease(text):
            return "disease"
        elif self.is_symptom(text):
            return "symptom"
        return None


# Global instance for easy access
_global_db = None


def get_medical_entity_database() -> MedicalEntityDatabase:
    """
    Get the global medical entity database instance.
    
    Returns:
        Singleton instance of MedicalEntityDatabase.
    """
    global _global_db
    if _global_db is None:
        _global_db = MedicalEntityDatabase()
    return _global_db
