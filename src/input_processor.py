"""
Input Processor component for the Medical TinyLM Explainer system.

This module provides the InputProcessor class that validates and normalizes
user input before it enters the query analysis pipeline.

Validates: Requirements 1.1, 1.2, 1.3, 1.4, 1.5
"""

from datetime import datetime
from src.data_models import NormalizedInput
from src.exceptions import ValidationError


class InputProcessor:
    """
    Processes and validates user input for the medical explainer system.
    
    The InputProcessor handles various input formats (keywords, sentences, paragraphs)
    and ensures input is valid before passing it to the query analyzer. It performs
    normalization while preserving medical terminology and special characters.
    
    Validates: Requirements 1.1, 1.2, 1.3, 1.4, 1.5
    """
    
    def __init__(self):
        """Initialize the InputProcessor."""
        pass
    
    def process(self, raw_input: str) -> NormalizedInput:
        """
        Validates and normalizes user input.
        
        This method accepts input in various formats (keywords, sentences, paragraphs),
        validates that the input is not empty or whitespace-only, and normalizes it
        while preserving medical terminology and special characters.
        
        Args:
            raw_input: Raw string input from user
            
        Returns:
            NormalizedInput object containing original and normalized text
            
        Raises:
            ValidationError: If input is empty, whitespace-only, or otherwise invalid
            
        Validates: Requirements 1.1, 1.2, 1.3, 1.4, 1.5, 9.1
        """
        # Validate input is not None
        if raw_input is None:
            raise ValidationError("Input cannot be None")
        
        # Validate input is not empty or whitespace-only (Requirement 1.4)
        if not raw_input or raw_input.strip() == "":
            raise ValidationError("Input cannot be empty or contain only whitespace")
        
        # Store original text
        original_text = raw_input
        
        # Normalize the input while preserving medical terminology (Requirement 1.5)
        # Trim leading and trailing whitespace
        normalized_text = raw_input.strip()
        
        # Normalize internal whitespace: replace multiple spaces with single space
        # while preserving sentence structure
        import re
        normalized_text = re.sub(r'\s+', ' ', normalized_text)
        
        # Create timestamp
        timestamp = datetime.now()
        
        # Return NormalizedInput object
        return NormalizedInput(
            original_text=original_text,
            normalized_text=normalized_text,
            timestamp=timestamp
        )
