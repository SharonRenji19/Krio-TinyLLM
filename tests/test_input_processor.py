"""
Unit tests for the InputProcessor component.

Tests the validation and normalization functionality of the InputProcessor class.
"""

import pytest
from datetime import datetime
from src.input_processor import InputProcessor
from src.data_models import NormalizedInput
from src.exceptions import ValidationError


class TestInputProcessor:
    """Test suite for InputProcessor class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.processor = InputProcessor()
    
    # Test valid input formats (Requirements 1.1, 1.2, 1.3)
    
    def test_process_keyword_input(self):
        """Test processing single keyword input."""
        result = self.processor.process("diabetes")
        
        assert isinstance(result, NormalizedInput)
        assert result.original_text == "diabetes"
        assert result.normalized_text == "diabetes"
        assert isinstance(result.timestamp, datetime)
    
    def test_process_sentence_input(self):
        """Test processing sentence input."""
        input_text = "what causes high blood pressure"
        result = self.processor.process(input_text)
        
        assert isinstance(result, NormalizedInput)
        assert result.original_text == input_text
        assert result.normalized_text == input_text
        assert isinstance(result.timestamp, datetime)
    
    def test_process_paragraph_input(self):
        """Test processing paragraph input."""
        input_text = "I have been experiencing headaches and fatigue for the past week. What could be causing these symptoms?"
        result = self.processor.process(input_text)
        
        assert isinstance(result, NormalizedInput)
        assert result.original_text == input_text
        assert "headaches" in result.normalized_text
        assert "fatigue" in result.normalized_text
        assert isinstance(result.timestamp, datetime)
    
    # Test whitespace handling (Requirement 1.4)
    
    def test_reject_empty_string(self):
        """Test that empty string raises ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            self.processor.process("")
        
        assert "empty" in str(exc_info.value).lower()
    
    def test_reject_whitespace_only(self):
        """Test that whitespace-only input raises ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            self.processor.process("   ")
        
        assert "whitespace" in str(exc_info.value).lower()
    
    def test_reject_tabs_and_newlines_only(self):
        """Test that input with only tabs and newlines raises ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            self.processor.process("\t\n\t\n")
        
        assert "whitespace" in str(exc_info.value).lower()
    
    def test_reject_none_input(self):
        """Test that None input raises ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            self.processor.process(None)
        
        assert "None" in str(exc_info.value)
    
    # Test normalization (Requirement 1.5)
    
    def test_trim_leading_whitespace(self):
        """Test that leading whitespace is trimmed."""
        result = self.processor.process("   diabetes")
        
        assert result.original_text == "   diabetes"
        assert result.normalized_text == "diabetes"
    
    def test_trim_trailing_whitespace(self):
        """Test that trailing whitespace is trimmed."""
        result = self.processor.process("diabetes   ")
        
        assert result.original_text == "diabetes   "
        assert result.normalized_text == "diabetes"
    
    def test_normalize_multiple_spaces(self):
        """Test that multiple spaces are normalized to single space."""
        result = self.processor.process("what  causes   high    blood pressure")
        
        assert result.original_text == "what  causes   high    blood pressure"
        assert result.normalized_text == "what causes high blood pressure"
    
    def test_preserve_medical_terminology(self):
        """Test that medical terminology is preserved during normalization."""
        medical_terms = [
            "diabetes mellitus",
            "hypertension",
            "myocardial infarction",
            "cerebrovascular accident",
            "chronic obstructive pulmonary disease"
        ]
        
        for term in medical_terms:
            result = self.processor.process(term)
            assert result.normalized_text == term
    
    def test_preserve_special_characters(self):
        """Test that special characters in medical terms are preserved."""
        inputs_with_special_chars = [
            "Type-2 diabetes",
            "COVID-19",
            "Crohn's disease",
            "Lou Gehrig's disease (ALS)",
            "blood pressure: 120/80"
        ]
        
        for input_text in inputs_with_special_chars:
            result = self.processor.process(input_text)
            # Check that special characters are preserved
            assert "-" in result.normalized_text or "'" in result.normalized_text or ":" in result.normalized_text or "/" in result.normalized_text or "(" in result.normalized_text
    
    def test_preserve_medical_abbreviations(self):
        """Test that medical abbreviations are preserved."""
        abbreviations = ["BP", "DM", "HTN", "COPD", "MI", "CVA"]
        
        for abbr in abbreviations:
            result = self.processor.process(abbr)
            assert result.normalized_text == abbr
    
    # Test error messages (Requirement 9.1)
    
    def test_validation_error_message_descriptive(self):
        """Test that ValidationError messages are descriptive."""
        with pytest.raises(ValidationError) as exc_info:
            self.processor.process("")
        
        error_message = str(exc_info.value)
        assert len(error_message) > 10  # Message should be descriptive
        assert "empty" in error_message.lower() or "whitespace" in error_message.lower()
    
    # Test edge cases
    
    def test_process_single_character(self):
        """Test processing single character input."""
        result = self.processor.process("a")
        
        assert result.normalized_text == "a"
    
    def test_process_numbers(self):
        """Test processing numeric input."""
        result = self.processor.process("120/80")
        
        assert result.normalized_text == "120/80"
    
    def test_process_mixed_whitespace(self):
        """Test processing input with mixed whitespace types."""
        result = self.processor.process("  diabetes \t mellitus  \n")
        
        assert result.normalized_text == "diabetes mellitus"
