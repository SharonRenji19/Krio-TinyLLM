"""
Unit tests for the Medical Entity Database.

Tests the functionality of the medical entity database including:
- Loading and accessing disease entities
- Loading and accessing symptom entities
- Medical abbreviation expansion
- Entity type classification

Requirements: 2.1, 2.2, 6.3
"""

import pytest
import json
import os
from src.medical_entity_database import MedicalEntityDatabase, get_medical_entity_database


class TestMedicalEntityDatabase:
    """Test suite for MedicalEntityDatabase class."""
    
    def test_database_loads_successfully(self):
        """Test that the database loads without errors."""
        db = MedicalEntityDatabase()
        assert db is not None
    
    def test_get_diseases_returns_list(self):
        """Test that get_diseases returns a non-empty list."""
        db = MedicalEntityDatabase()
        diseases = db.get_diseases()
        assert isinstance(diseases, list)
        assert len(diseases) > 0
    
    def test_get_symptoms_returns_list(self):
        """Test that get_symptoms returns a non-empty list."""
        db = MedicalEntityDatabase()
        symptoms = db.get_symptoms()
        assert isinstance(symptoms, list)
        assert len(symptoms) > 0
    
    def test_get_abbreviations_returns_dict(self):
        """Test that get_abbreviations returns a non-empty dictionary."""
        db = MedicalEntityDatabase()
        abbreviations = db.get_abbreviations()
        assert isinstance(abbreviations, dict)
        assert len(abbreviations) > 0
    
    def test_diseases_have_required_fields(self):
        """Test that disease entities have name, aliases, and type fields."""
        db = MedicalEntityDatabase()
        diseases = db.get_diseases()
        
        for disease in diseases:
            assert "name" in disease
            assert "aliases" in disease
            assert "type" in disease
            assert disease["type"] == "disease"
            assert isinstance(disease["name"], str)
            assert isinstance(disease["aliases"], list)
    
    def test_symptoms_have_required_fields(self):
        """Test that symptom entities have name, aliases, and type fields."""
        db = MedicalEntityDatabase()
        symptoms = db.get_symptoms()
        
        for symptom in symptoms:
            assert "name" in symptom
            assert "aliases" in symptom
            assert "type" in symptom
            assert symptom["type"] == "symptom"
            assert isinstance(symptom["name"], str)
            assert isinstance(symptom["aliases"], list)
    
    def test_database_contains_required_diseases(self):
        """Test that database contains the required diseases from task description."""
        db = MedicalEntityDatabase()
        disease_names = db.get_all_disease_names()
        
        required_diseases = ["diabetes", "hypertension", "asthma", "arthritis"]
        for disease in required_diseases:
            assert disease in disease_names, f"Required disease '{disease}' not found"
    
    def test_database_contains_required_symptoms(self):
        """Test that database contains the required symptoms from task description."""
        db = MedicalEntityDatabase()
        symptom_names = db.get_all_symptom_names()
        
        required_symptoms = ["fever", "headache", "fatigue", "nausea"]
        for symptom in required_symptoms:
            assert symptom in symptom_names, f"Required symptom '{symptom}' not found"
    
    def test_database_contains_required_abbreviations(self):
        """Test that database contains the required abbreviations from task description."""
        db = MedicalEntityDatabase()
        abbreviations = db.get_abbreviations()
        
        required_abbrevs = {
            "bp": "blood pressure",
            "dm": "diabetes mellitus",
            "htn": "hypertension"
        }
        
        for abbrev, expansion in required_abbrevs.items():
            assert abbrev in abbreviations, f"Required abbreviation '{abbrev}' not found"
            assert abbreviations[abbrev] == expansion, \
                f"Abbreviation '{abbrev}' has wrong expansion: {abbreviations[abbrev]}"
    
    def test_expand_abbreviation_case_insensitive(self):
        """Test that abbreviation expansion is case-insensitive."""
        db = MedicalEntityDatabase()
        
        # Test various cases
        assert db.expand_abbreviation("BP") == "blood pressure"
        assert db.expand_abbreviation("bp") == "blood pressure"
        assert db.expand_abbreviation("Bp") == "blood pressure"
        assert db.expand_abbreviation("bP") == "blood pressure"
    
    def test_expand_abbreviation_returns_none_for_unknown(self):
        """Test that expand_abbreviation returns None for unknown abbreviations."""
        db = MedicalEntityDatabase()
        assert db.expand_abbreviation("XYZ") is None
        assert db.expand_abbreviation("unknown") is None
    
    def test_is_disease_recognizes_diseases(self):
        """Test that is_disease correctly identifies disease names."""
        db = MedicalEntityDatabase()
        
        # Test primary names
        assert db.is_disease("diabetes") is True
        assert db.is_disease("hypertension") is True
        assert db.is_disease("asthma") is True
        
        # Test case insensitivity
        assert db.is_disease("DIABETES") is True
        assert db.is_disease("Hypertension") is True
    
    def test_is_disease_recognizes_aliases(self):
        """Test that is_disease recognizes disease aliases."""
        db = MedicalEntityDatabase()
        
        # Test aliases
        assert db.is_disease("high blood pressure") is True  # alias for hypertension
        assert db.is_disease("diabetes mellitus") is True  # alias for diabetes
    
    def test_is_disease_rejects_non_diseases(self):
        """Test that is_disease returns False for non-disease terms."""
        db = MedicalEntityDatabase()
        
        assert db.is_disease("fever") is False  # This is a symptom
        assert db.is_disease("headache") is False  # This is a symptom
        assert db.is_disease("unknown_disease") is False
    
    def test_is_symptom_recognizes_symptoms(self):
        """Test that is_symptom correctly identifies symptom names."""
        db = MedicalEntityDatabase()
        
        # Test primary names
        assert db.is_symptom("fever") is True
        assert db.is_symptom("headache") is True
        assert db.is_symptom("fatigue") is True
        
        # Test case insensitivity
        assert db.is_symptom("FEVER") is True
        assert db.is_symptom("Headache") is True
    
    def test_is_symptom_recognizes_aliases(self):
        """Test that is_symptom recognizes symptom aliases."""
        db = MedicalEntityDatabase()
        
        # Test aliases
        assert db.is_symptom("tiredness") is True  # alias for fatigue
        assert db.is_symptom("high temperature") is True  # alias for fever
    
    def test_is_symptom_rejects_non_symptoms(self):
        """Test that is_symptom returns False for non-symptom terms."""
        db = MedicalEntityDatabase()
        
        assert db.is_symptom("diabetes") is False  # This is a disease
        assert db.is_symptom("hypertension") is False  # This is a disease
        assert db.is_symptom("unknown_symptom") is False
    
    def test_is_abbreviation_recognizes_abbreviations(self):
        """Test that is_abbreviation correctly identifies abbreviations."""
        db = MedicalEntityDatabase()
        
        assert db.is_abbreviation("bp") is True
        assert db.is_abbreviation("dm") is True
        assert db.is_abbreviation("htn") is True
        
        # Test case insensitivity
        assert db.is_abbreviation("BP") is True
        assert db.is_abbreviation("DM") is True
    
    def test_is_abbreviation_rejects_non_abbreviations(self):
        """Test that is_abbreviation returns False for non-abbreviations."""
        db = MedicalEntityDatabase()
        
        assert db.is_abbreviation("diabetes") is False
        assert db.is_abbreviation("fever") is False
        assert db.is_abbreviation("xyz") is False
    
    def test_get_entity_type_for_diseases(self):
        """Test that get_entity_type returns 'disease' for disease entities."""
        db = MedicalEntityDatabase()
        
        assert db.get_entity_type("diabetes") == "disease"
        assert db.get_entity_type("hypertension") == "disease"
        assert db.get_entity_type("asthma") == "disease"
    
    def test_get_entity_type_for_symptoms(self):
        """Test that get_entity_type returns 'symptom' for symptom entities."""
        db = MedicalEntityDatabase()
        
        assert db.get_entity_type("fever") == "symptom"
        assert db.get_entity_type("headache") == "symptom"
        assert db.get_entity_type("fatigue") == "symptom"
    
    def test_get_entity_type_returns_none_for_unknown(self):
        """Test that get_entity_type returns None for unknown entities."""
        db = MedicalEntityDatabase()
        
        assert db.get_entity_type("unknown_entity") is None
        assert db.get_entity_type("xyz") is None
    
    def test_get_all_disease_names_includes_aliases(self):
        """Test that get_all_disease_names includes both names and aliases."""
        db = MedicalEntityDatabase()
        disease_names = db.get_all_disease_names()
        
        # Should include primary name
        assert "diabetes" in disease_names
        
        # Should include aliases
        assert "diabetes mellitus" in disease_names
        assert "high blood pressure" in disease_names
    
    def test_get_all_symptom_names_includes_aliases(self):
        """Test that get_all_symptom_names includes both names and aliases."""
        db = MedicalEntityDatabase()
        symptom_names = db.get_all_symptom_names()
        
        # Should include primary name
        assert "fever" in symptom_names
        
        # Should include aliases
        assert "high temperature" in symptom_names
        assert "tiredness" in symptom_names
    
    def test_global_database_singleton(self):
        """Test that get_medical_entity_database returns a singleton instance."""
        db1 = get_medical_entity_database()
        db2 = get_medical_entity_database()
        
        assert db1 is db2, "Should return the same instance"
    
    def test_database_file_not_found_raises_error(self):
        """Test that FileNotFoundError is raised if database file doesn't exist."""
        with pytest.raises(FileNotFoundError):
            MedicalEntityDatabase(database_path="/nonexistent/path/database.json")
    
    def test_invalid_json_raises_error(self, tmp_path):
        """Test that ValueError is raised for invalid JSON."""
        # Create a temporary file with invalid JSON
        invalid_json_file = tmp_path / "invalid.json"
        invalid_json_file.write_text("{ invalid json }")
        
        with pytest.raises(ValueError, match="Invalid JSON"):
            MedicalEntityDatabase(database_path=str(invalid_json_file))


class TestMedicalEntityDatabaseIntegration:
    """Integration tests for medical entity database usage."""
    
    def test_database_supports_query_analyzer_workflow(self):
        """Test that database supports typical Query Analyzer usage patterns."""
        db = MedicalEntityDatabase()
        
        # Simulate Query Analyzer checking for entities in user input
        user_input = "what causes diabetes and high blood pressure"
        words = user_input.lower().split()
        
        found_entities = []
        for word in words:
            entity_type = db.get_entity_type(word)
            if entity_type:
                found_entities.append((word, entity_type))
        
        # Should find at least "diabetes" as a disease
        assert len(found_entities) > 0
        assert ("diabetes", "disease") in found_entities
    
    def test_database_supports_abbreviation_expansion_workflow(self):
        """Test that database supports abbreviation expansion in queries."""
        db = MedicalEntityDatabase()
        
        # Simulate Query Analyzer expanding abbreviations
        user_input = "what is BP and DM"
        words = user_input.split()
        
        expanded_words = []
        for word in words:
            if db.is_abbreviation(word):
                expansion = db.expand_abbreviation(word)
                expanded_words.append(expansion)
            else:
                expanded_words.append(word)
        
        # Should expand BP and DM
        assert "blood pressure" in expanded_words
        assert "diabetes mellitus" in expanded_words
    
    def test_database_has_sufficient_entities_for_testing(self):
        """Test that database has enough entities for comprehensive testing."""
        db = MedicalEntityDatabase()
        
        # Should have at least 10 diseases for good test coverage
        assert len(db.get_diseases()) >= 10
        
        # Should have at least 15 symptoms for good test coverage
        assert len(db.get_symptoms()) >= 15
        
        # Should have at least 20 abbreviations for good test coverage
        assert len(db.get_abbreviations()) >= 20
