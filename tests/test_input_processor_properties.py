"""
Property-based tests for the InputProcessor component.

These tests verify universal properties that should hold across all valid inputs
using the Hypothesis framework for property-based testing.

Feature: medical-tinylm-explainer
"""

import pytest
from hypothesis import given, strategies as st, settings
from datetime import datetime
from src.input_processor import InputProcessor
from src.data_models import NormalizedInput
from src.exceptions import ValidationError


# Custom strategies for generating valid medical inputs

@st.composite
def valid_keyword_input(draw):
    """
    Generate valid keyword inputs (single words or short phrases).
    
    Keywords are typically 1-3 words representing medical terms.
    """
    # Generate 1-3 words
    num_words = draw(st.integers(min_value=1, max_value=3))
    words = [draw(st.text(
        alphabet=st.characters(whitelist_categories=('Lu', 'Ll'), min_codepoint=65, max_codepoint=122),
        min_size=2,
        max_size=15
    )) for _ in range(num_words)]
    
    # Join with spaces
    keyword = ' '.join(words)
    return keyword


@st.composite
def valid_sentence_input(draw):
    """
    Generate valid sentence inputs (questions or statements).
    
    Sentences are typically 3-20 words forming a coherent query.
    """
    # Generate 3-20 words
    num_words = draw(st.integers(min_value=3, max_value=20))
    words = [draw(st.text(
        alphabet=st.characters(whitelist_categories=('Lu', 'Ll'), min_codepoint=65, max_codepoint=122),
        min_size=2,
        max_size=12
    )) for _ in range(num_words)]
    
    # Join with spaces and optionally add punctuation
    sentence = ' '.join(words)
    punctuation = draw(st.sampled_from(['', '?', '.']))
    return sentence + punctuation


@st.composite
def valid_paragraph_input(draw):
    """
    Generate valid paragraph inputs (multiple sentences).
    
    Paragraphs are typically 2-5 sentences describing symptoms or conditions.
    """
    # Generate 2-5 sentences
    num_sentences = draw(st.integers(min_value=2, max_value=5))
    sentences = []
    
    for _ in range(num_sentences):
        # Generate 3-15 words per sentence
        num_words = draw(st.integers(min_value=3, max_value=15))
        words = [draw(st.text(
            alphabet=st.characters(whitelist_categories=('Lu', 'Ll'), min_codepoint=65, max_codepoint=122),
            min_size=2,
            max_size=12
        )) for _ in range(num_words)]
        
        sentence = ' '.join(words)
        punctuation = draw(st.sampled_from(['.', '?', '!']))
        sentences.append(sentence + punctuation)
    
    # Join sentences with spaces
    paragraph = ' '.join(sentences)
    return paragraph


@st.composite
def valid_input_with_special_chars(draw):
    """
    Generate valid inputs containing special characters common in medical terms.
    
    Medical terms often contain hyphens, apostrophes, slashes, and parentheses.
    """
    # Base text
    base_text = draw(st.text(
        alphabet=st.characters(whitelist_categories=('Lu', 'Ll'), min_codepoint=65, max_codepoint=122),
        min_size=3,
        max_size=20
    ))
    
    # Add special characters
    special_char = draw(st.sampled_from(['-', "'", '/', '(', ')', ':', ',']))
    
    # Insert special character at a random position (not at start or end)
    if len(base_text) > 2:
        pos = draw(st.integers(min_value=1, max_value=len(base_text)-1))
        result = base_text[:pos] + special_char + base_text[pos:]
    else:
        result = base_text + special_char + base_text
    
    return result


@st.composite
def medical_term_with_special_chars(draw):
    """
    Generate medical terms with special characters commonly found in medical terminology.
    
    Medical terms often contain:
    - Hyphens: e.g., "non-Hodgkin", "anti-inflammatory", "beta-blocker"
    - Apostrophes: e.g., "Crohn's disease", "Alzheimer's"
    - Slashes: e.g., "and/or", "mg/dL", "beats/minute"
    - Parentheses: e.g., "type 2 (diabetes)", "ACE (inhibitor)"
    - Numbers: e.g., "COVID-19", "Type 2", "B12"
    - Periods: e.g., "Dr.", "mg.", "etc."
    - Commas: e.g., "fever, chills, fatigue"
    """
    # Common medical term patterns
    patterns = [
        # Hyphenated terms
        lambda: f"{draw(st.text(alphabet='abcdefghijklmnopqrstuvwxyz', min_size=3, max_size=10))}-{draw(st.text(alphabet='abcdefghijklmnopqrstuvwxyz', min_size=3, max_size=10))}",
        # Terms with apostrophes
        lambda: f"{draw(st.text(alphabet='ABCDEFGHIJKLMNOPQRSTUVWXYZ', min_size=3, max_size=10))}'s disease",
        # Terms with slashes
        lambda: f"{draw(st.text(alphabet='abcdefghijklmnopqrstuvwxyz', min_size=2, max_size=5))}/{draw(st.text(alphabet='abcdefghijklmnopqrstuvwxyz', min_size=2, max_size=5))}",
        # Terms with parentheses
        lambda: f"{draw(st.text(alphabet='abcdefghijklmnopqrstuvwxyz', min_size=3, max_size=10))} ({draw(st.text(alphabet='abcdefghijklmnopqrstuvwxyz', min_size=3, max_size=8))})",
        # Terms with numbers
        lambda: f"{draw(st.text(alphabet='ABCDEFGHIJKLMNOPQRSTUVWXYZ', min_size=3, max_size=8))}-{draw(st.integers(min_value=1, max_value=99))}",
        # Terms with periods
        lambda: f"{draw(st.text(alphabet='abcdefghijklmnopqrstuvwxyz', min_size=2, max_size=5))}.",
        # Terms with commas (lists)
        lambda: f"{draw(st.text(alphabet='abcdefghijklmnopqrstuvwxyz', min_size=3, max_size=8))}, {draw(st.text(alphabet='abcdefghijklmnopqrstuvwxyz', min_size=3, max_size=8))}",
        # Mixed special characters
        lambda: f"{draw(st.text(alphabet='abcdefghijklmnopqrstuvwxyz', min_size=2, max_size=6))}-{draw(st.text(alphabet='abcdefghijklmnopqrstuvwxyz', min_size=2, max_size=6))}'s",
    ]
    
    pattern = draw(st.sampled_from(patterns))
    return pattern()


class TestInputProcessorProperties:
    """Property-based test suite for InputProcessor class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.processor = InputProcessor()
    
    # Property 1: Input Format Acceptance
    # Feature: medical-tinylm-explainer, Property 1: Input Format Acceptance
    # **Validates: Requirements 1.1, 1.2, 1.3**
    
    @settings(max_examples=100)
    @given(valid_keyword_input())
    def test_property_accepts_keyword_inputs(self, keyword_input):
        """
        Property 1: Input Format Acceptance (Keywords)
        
        **Validates: Requirements 1.1**
        
        For any valid keyword input (1-3 words), the Input_Processor should 
        successfully accept and normalize it, producing a NormalizedInput object.
        """
        # Execute
        result = self.processor.process(keyword_input)
        
        # Verify: Should return NormalizedInput object
        assert isinstance(result, NormalizedInput), \
            f"Expected NormalizedInput, got {type(result)}"
        
        # Verify: Should have original text
        assert result.original_text == keyword_input, \
            "Original text should match input"
        
        # Verify: Should have normalized text (non-empty)
        assert result.normalized_text, \
            "Normalized text should not be empty"
        assert isinstance(result.normalized_text, str), \
            "Normalized text should be a string"
        
        # Verify: Should have timestamp
        assert isinstance(result.timestamp, datetime), \
            "Timestamp should be a datetime object"
        
        # Verify: Normalized text should be trimmed
        assert result.normalized_text == result.normalized_text.strip(), \
            "Normalized text should be trimmed"
    
    @settings(max_examples=100)
    @given(valid_sentence_input())
    def test_property_accepts_sentence_inputs(self, sentence_input):
        """
        Property 1: Input Format Acceptance (Sentences)
        
        **Validates: Requirements 1.2**
        
        For any valid sentence input (3-20 words), the Input_Processor should 
        successfully accept and normalize it, producing a NormalizedInput object.
        """
        # Execute
        result = self.processor.process(sentence_input)
        
        # Verify: Should return NormalizedInput object
        assert isinstance(result, NormalizedInput), \
            f"Expected NormalizedInput, got {type(result)}"
        
        # Verify: Should have original text
        assert result.original_text == sentence_input, \
            "Original text should match input"
        
        # Verify: Should have normalized text (non-empty)
        assert result.normalized_text, \
            "Normalized text should not be empty"
        assert isinstance(result.normalized_text, str), \
            "Normalized text should be a string"
        
        # Verify: Should have timestamp
        assert isinstance(result.timestamp, datetime), \
            "Timestamp should be a datetime object"
        
        # Verify: Normalized text should be trimmed
        assert result.normalized_text == result.normalized_text.strip(), \
            "Normalized text should be trimmed"
    
    @settings(max_examples=100)
    @given(valid_paragraph_input())
    def test_property_accepts_paragraph_inputs(self, paragraph_input):
        """
        Property 1: Input Format Acceptance (Paragraphs)
        
        **Validates: Requirements 1.3**
        
        For any valid paragraph input (2-5 sentences), the Input_Processor should 
        successfully accept and normalize it, producing a NormalizedInput object.
        """
        # Execute
        result = self.processor.process(paragraph_input)
        
        # Verify: Should return NormalizedInput object
        assert isinstance(result, NormalizedInput), \
            f"Expected NormalizedInput, got {type(result)}"
        
        # Verify: Should have original text
        assert result.original_text == paragraph_input, \
            "Original text should match input"
        
        # Verify: Should have normalized text (non-empty)
        assert result.normalized_text, \
            "Normalized text should not be empty"
        assert isinstance(result.normalized_text, str), \
            "Normalized text should be a string"
        
        # Verify: Should have timestamp
        assert isinstance(result.timestamp, datetime), \
            "Timestamp should be a datetime object"
        
        # Verify: Normalized text should be trimmed
        assert result.normalized_text == result.normalized_text.strip(), \
            "Normalized text should be trimmed"
    
    @settings(max_examples=100)
    @given(valid_input_with_special_chars())
    def test_property_accepts_inputs_with_special_characters(self, input_with_special):
        """
        Property 1: Input Format Acceptance (Special Characters)
        
        **Validates: Requirements 1.1, 1.2, 1.3, 1.5**
        
        For any valid input containing special characters (hyphens, apostrophes, etc.),
        the Input_Processor should successfully accept and normalize it.
        """
        # Execute
        result = self.processor.process(input_with_special)
        
        # Verify: Should return NormalizedInput object
        assert isinstance(result, NormalizedInput), \
            f"Expected NormalizedInput, got {type(result)}"
        
        # Verify: Should have original text
        assert result.original_text == input_with_special, \
            "Original text should match input"
        
        # Verify: Should have normalized text (non-empty)
        assert result.normalized_text, \
            "Normalized text should not be empty"
        
        # Verify: Should have timestamp
        assert isinstance(result.timestamp, datetime), \
            "Timestamp should be a datetime object"
    
    @settings(max_examples=100)
    @given(st.text(
        alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Pd', 'Po'), min_codepoint=32, max_codepoint=126),
        min_size=1,
        max_size=500
    ).filter(lambda s: s.strip() != ""))
    def test_property_accepts_any_non_empty_text(self, text_input):
        """
        Property 1: Input Format Acceptance (General)
        
        **Validates: Requirements 1.1, 1.2, 1.3**
        
        For any non-empty text input (after stripping), the Input_Processor should 
        successfully accept and normalize it, producing a NormalizedInput object.
        
        This is the most general form of the property, testing that any valid
        text input is accepted regardless of format.
        """
        # Execute
        result = self.processor.process(text_input)
        
        # Verify: Should return NormalizedInput object
        assert isinstance(result, NormalizedInput), \
            f"Expected NormalizedInput, got {type(result)}"
        
        # Verify: Should have original text
        assert result.original_text == text_input, \
            "Original text should match input"
        
        # Verify: Should have normalized text (non-empty)
        assert result.normalized_text, \
            "Normalized text should not be empty"
        assert result.normalized_text.strip(), \
            "Normalized text should not be whitespace-only"
        
        # Verify: Should have timestamp
        assert isinstance(result.timestamp, datetime), \
            "Timestamp should be a datetime object"
        
        # Verify: Normalized text should be trimmed
        assert result.normalized_text == result.normalized_text.strip(), \
            "Normalized text should be trimmed"

    # Property 2: Whitespace Rejection
    # Feature: medical-tinylm-explainer, Property 2: Whitespace Rejection
    # **Validates: Requirements 1.4**
    
    @settings(max_examples=100)
    @given(st.text(alphabet=" \t\n\r\f\v", min_size=0, max_size=100))
    def test_property_rejects_whitespace_only_inputs(self, whitespace_input):
        """
        Property 2: Whitespace Rejection
        
        **Validates: Requirements 1.4**
        
        For any string composed entirely of whitespace characters (spaces, tabs, 
        newlines, etc.) or empty string, the Input_Processor should reject it 
        and raise a ValidationError.
        
        This property ensures that the system does not accept meaningless input
        that contains no actual content. The test uses Python's definition of
        whitespace characters: space, tab, newline, carriage return, form feed,
        and vertical tab.
        """
        # Execute and verify: Should raise ValidationError
        with pytest.raises(ValidationError) as exc_info:
            self.processor.process(whitespace_input)
        
        # Verify: Error message should be descriptive
        assert "empty" in str(exc_info.value).lower() or "whitespace" in str(exc_info.value).lower(), \
            f"Error message should mention 'empty' or 'whitespace', got: {exc_info.value}"
    
    @settings(max_examples=100)
    @given(st.just(""))
    def test_property_rejects_empty_string(self, empty_input):
        """
        Property 2: Whitespace Rejection (Empty String)
        
        **Validates: Requirements 1.4**
        
        For an empty string, the Input_Processor should reject it and raise 
        a ValidationError.
        """
        # Execute and verify: Should raise ValidationError
        with pytest.raises(ValidationError) as exc_info:
            self.processor.process(empty_input)
        
        # Verify: Error message should be descriptive
        assert "empty" in str(exc_info.value).lower() or "whitespace" in str(exc_info.value).lower(), \
            f"Error message should mention 'empty' or 'whitespace', got: {exc_info.value}"
    
    @settings(max_examples=100)
    @given(st.sampled_from([" ", "  ", "   ", "\t", "\n", "\r", "\r\n", " \t ", " \n ", "\t\n\r"]))
    def test_property_rejects_common_whitespace_patterns(self, whitespace_pattern):
        """
        Property 2: Whitespace Rejection (Common Patterns)
        
        **Validates: Requirements 1.4**
        
        For common whitespace patterns (spaces, tabs, newlines, combinations),
        the Input_Processor should reject them and raise a ValidationError.
        """
        # Execute and verify: Should raise ValidationError
        with pytest.raises(ValidationError) as exc_info:
            self.processor.process(whitespace_pattern)
        
        # Verify: Error message should be descriptive
        assert "empty" in str(exc_info.value).lower() or "whitespace" in str(exc_info.value).lower(), \
            f"Error message should mention 'empty' or 'whitespace', got: {exc_info.value}"

    # Property 3: Medical Terminology Preservation
    # Feature: medical-tinylm-explainer, Property 3: Medical Terminology Preservation
    # **Validates: Requirements 1.5**
    
    @settings(max_examples=100)
    @given(medical_term_with_special_chars())
    def test_property_preserves_medical_terminology_and_special_chars(self, medical_input):
        """
        Property 3: Medical Terminology Preservation
        
        **Validates: Requirements 1.5**
        
        For any input containing medical terminology and special characters 
        (hyphens, apostrophes, slashes, parentheses, numbers, periods, commas),
        normalization should preserve these elements in the normalized text.
        
        This property ensures that medical terms like "COVID-19", "Crohn's disease",
        "mg/dL", "type 2 (diabetes)", etc. are not corrupted during normalization.
        The normalization process should only trim whitespace and normalize internal
        spacing, but preserve all meaningful characters.
        """
        # Execute
        result = self.processor.process(medical_input)
        
        # Verify: Should return NormalizedInput object
        assert isinstance(result, NormalizedInput), \
            f"Expected NormalizedInput, got {type(result)}"
        
        # Verify: Original text should be preserved exactly
        assert result.original_text == medical_input, \
            "Original text should match input exactly"
        
        # Extract special characters from input
        special_chars = set()
        for char in medical_input:
            if char in "-'/().,0123456789":
                special_chars.add(char)
        
        # Verify: All special characters should be preserved in normalized text
        for char in special_chars:
            assert char in result.normalized_text, \
                f"Special character '{char}' should be preserved in normalized text. " \
                f"Input: '{medical_input}', Normalized: '{result.normalized_text}'"
        
        # Verify: The core content (non-whitespace) should be preserved
        # Remove all whitespace for comparison
        input_no_ws = ''.join(medical_input.split())
        normalized_no_ws = ''.join(result.normalized_text.split())
        
        assert input_no_ws == normalized_no_ws, \
            f"Core content should be preserved. " \
            f"Input (no whitespace): '{input_no_ws}', " \
            f"Normalized (no whitespace): '{normalized_no_ws}'"
        
        # Verify: Normalized text should be trimmed
        assert result.normalized_text == result.normalized_text.strip(), \
            "Normalized text should be trimmed"
        
        # Verify: Should have timestamp
        assert isinstance(result.timestamp, datetime), \
            "Timestamp should be a datetime object"
    
    @settings(max_examples=100)
    @given(st.sampled_from([
        "COVID-19",
        "Crohn's disease",
        "Alzheimer's",
        "non-Hodgkin lymphoma",
        "anti-inflammatory",
        "beta-blocker",
        "mg/dL",
        "beats/minute",
        "type 2 (diabetes)",
        "ACE (inhibitor)",
        "vitamin B12",
        "Type 2 diabetes",
        "Dr. Smith",
        "fever, chills, fatigue",
        "high blood pressure (hypertension)",
        "COVID-19 symptoms",
        "non-steroidal anti-inflammatory drug (NSAID)",
        "hemoglobin A1c (HbA1c)",
    ]))
    def test_property_preserves_real_medical_terms(self, real_medical_term):
        """
        Property 3: Medical Terminology Preservation (Real Examples)
        
        **Validates: Requirements 1.5**
        
        For real-world medical terms with special characters, normalization 
        should preserve all characters exactly (except for whitespace normalization).
        
        This test uses actual medical terminology to ensure the system handles
        real-world inputs correctly.
        """
        # Execute
        result = self.processor.process(real_medical_term)
        
        # Verify: Should return NormalizedInput object
        assert isinstance(result, NormalizedInput), \
            f"Expected NormalizedInput, got {type(result)}"
        
        # Verify: Original text should be preserved exactly
        assert result.original_text == real_medical_term, \
            "Original text should match input exactly"
        
        # Verify: The core content (non-whitespace) should be preserved
        # Remove all whitespace for comparison
        input_no_ws = ''.join(real_medical_term.split())
        normalized_no_ws = ''.join(result.normalized_text.split())
        
        assert input_no_ws == normalized_no_ws, \
            f"Core content should be preserved for '{real_medical_term}'. " \
            f"Input (no whitespace): '{input_no_ws}', " \
            f"Normalized (no whitespace): '{normalized_no_ws}'"
        
        # Verify: Normalized text should only differ in whitespace normalization
        # (multiple spaces should become single spaces, leading/trailing trimmed)
        import re
        expected_normalized = re.sub(r'\s+', ' ', real_medical_term.strip())
        assert result.normalized_text == expected_normalized, \
            f"Normalized text should match expected normalization. " \
            f"Expected: '{expected_normalized}', Got: '{result.normalized_text}'"
        
        # Verify: Should have timestamp
        assert isinstance(result.timestamp, datetime), \
            "Timestamp should be a datetime object"
    
    @settings(max_examples=100)
    @given(st.text(
        alphabet=st.characters(
            whitelist_categories=('Lu', 'Ll', 'Nd'),
            whitelist_characters="-'/().,;:!? ",
            min_codepoint=32,
            max_codepoint=126
        ),
        min_size=1,
        max_size=200
    ).filter(lambda s: s.strip() != ""))
    def test_property_preserves_any_special_characters(self, input_with_specials):
        """
        Property 3: Medical Terminology Preservation (General)
        
        **Validates: Requirements 1.5**
        
        For any input containing letters, numbers, and common special characters,
        normalization should preserve all non-whitespace characters.
        
        This is the most general form of the property, ensuring that any special
        characters that might appear in medical terminology are preserved.
        """
        # Execute
        result = self.processor.process(input_with_specials)
        
        # Verify: Should return NormalizedInput object
        assert isinstance(result, NormalizedInput), \
            f"Expected NormalizedInput, got {type(result)}"
        
        # Verify: Original text should be preserved exactly
        assert result.original_text == input_with_specials, \
            "Original text should match input exactly"
        
        # Verify: The core content (non-whitespace) should be preserved
        # Remove all whitespace for comparison
        input_no_ws = ''.join(input_with_specials.split())
        normalized_no_ws = ''.join(result.normalized_text.split())
        
        assert input_no_ws == normalized_no_ws, \
            f"All non-whitespace characters should be preserved. " \
            f"Input (no whitespace): '{input_no_ws}', " \
            f"Normalized (no whitespace): '{normalized_no_ws}'"
        
        # Verify: Normalized text should be trimmed
        assert result.normalized_text == result.normalized_text.strip(), \
            "Normalized text should be trimmed"
        
        # Verify: Should have timestamp
        assert isinstance(result.timestamp, datetime), \
            "Timestamp should be a datetime object"

    # Property 17: Input Validation Error Messages
    # Feature: medical-tinylm-explainer, Property 17: Input Validation Error Messages
    # **Validates: Requirements 9.1**
    
    @settings(max_examples=100)
    @given(st.text(alphabet=" \t\n\r\f\v", min_size=0, max_size=100))
    def test_property_validation_error_messages_for_whitespace(self, invalid_input):
        """
        Property 17: Input Validation Error Messages (Whitespace)
        
        **Validates: Requirements 9.1**
        
        For any invalid input that fails validation (whitespace-only or empty),
        the Input_Processor should return an error message that describes why 
        the input was rejected.
        
        The error message should be descriptive and help the user understand
        what went wrong. It should mention that the input is empty or contains
        only whitespace.
        """
        # Execute and verify: Should raise ValidationError
        with pytest.raises(ValidationError) as exc_info:
            self.processor.process(invalid_input)
        
        # Verify: Error should be a ValidationError
        assert isinstance(exc_info.value, ValidationError), \
            f"Expected ValidationError, got {type(exc_info.value)}"
        
        # Verify: Error message should be descriptive and non-empty
        error_message = str(exc_info.value)
        assert error_message, \
            "Error message should not be empty"
        assert len(error_message) > 0, \
            "Error message should have content"
        
        # Verify: Error message should describe the problem
        # It should mention "empty" or "whitespace" to explain why input was rejected
        error_message_lower = error_message.lower()
        assert "empty" in error_message_lower or "whitespace" in error_message_lower, \
            f"Error message should describe the validation failure (mention 'empty' or 'whitespace'). " \
            f"Got: '{error_message}'"
        
        # Verify: Error message should be user-friendly (not just a technical error)
        # It should not be just a stack trace or technical jargon
        assert not error_message.startswith("Traceback"), \
            "Error message should not be a stack trace"
        assert not error_message.startswith("Exception"), \
            "Error message should be user-friendly, not just 'Exception'"
    
    @settings(max_examples=100)
    @given(st.just(""))
    def test_property_validation_error_messages_for_empty_string(self, empty_input):
        """
        Property 17: Input Validation Error Messages (Empty String)
        
        **Validates: Requirements 9.1**
        
        For an empty string input, the Input_Processor should return a descriptive
        error message explaining that the input cannot be empty.
        """
        # Execute and verify: Should raise ValidationError
        with pytest.raises(ValidationError) as exc_info:
            self.processor.process(empty_input)
        
        # Verify: Error should be a ValidationError
        assert isinstance(exc_info.value, ValidationError), \
            f"Expected ValidationError, got {type(exc_info.value)}"
        
        # Verify: Error message should be descriptive
        error_message = str(exc_info.value)
        assert error_message, \
            "Error message should not be empty"
        
        # Verify: Error message should describe the problem
        error_message_lower = error_message.lower()
        assert "empty" in error_message_lower or "whitespace" in error_message_lower, \
            f"Error message should describe why input was rejected. Got: '{error_message}'"
    
    @settings(max_examples=100)
    @given(st.just(None))
    def test_property_validation_error_messages_for_none_input(self, none_input):
        """
        Property 17: Input Validation Error Messages (None Input)
        
        **Validates: Requirements 9.1**
        
        For None input, the Input_Processor should return a descriptive error
        message explaining that the input cannot be None.
        """
        # Execute and verify: Should raise ValidationError
        with pytest.raises(ValidationError) as exc_info:
            self.processor.process(none_input)
        
        # Verify: Error should be a ValidationError
        assert isinstance(exc_info.value, ValidationError), \
            f"Expected ValidationError, got {type(exc_info.value)}"
        
        # Verify: Error message should be descriptive
        error_message = str(exc_info.value)
        assert error_message, \
            "Error message should not be empty"
        
        # Verify: Error message should describe the problem
        error_message_lower = error_message.lower()
        assert "none" in error_message_lower or "null" in error_message_lower or "empty" in error_message_lower, \
            f"Error message should describe why input was rejected. Got: '{error_message}'"
    
    @settings(max_examples=100)
    @given(st.sampled_from([
        "",           # Empty string
        " ",          # Single space
        "  ",         # Multiple spaces
        "\t",         # Tab
        "\n",         # Newline
        "\r",         # Carriage return
        "\r\n",       # Windows newline
        " \t ",       # Mixed whitespace
        " \n ",       # Space-newline-space
        "\t\n\r",     # Multiple whitespace types
        "   \t\n  ",  # Complex whitespace
    ]))
    def test_property_validation_error_messages_are_consistent(self, invalid_input):
        """
        Property 17: Input Validation Error Messages (Consistency)
        
        **Validates: Requirements 9.1**
        
        For various types of invalid inputs (empty, whitespace-only), the error
        messages should be consistent and always descriptive. All invalid inputs
        of the same category should produce similar error messages.
        """
        # Execute and verify: Should raise ValidationError
        with pytest.raises(ValidationError) as exc_info:
            self.processor.process(invalid_input)
        
        # Verify: Error should be a ValidationError
        assert isinstance(exc_info.value, ValidationError), \
            f"Expected ValidationError, got {type(exc_info.value)}"
        
        # Verify: Error message should be descriptive
        error_message = str(exc_info.value)
        assert error_message, \
            "Error message should not be empty"
        assert len(error_message) > 10, \
            f"Error message should be descriptive (more than 10 characters). Got: '{error_message}'"
        
        # Verify: Error message should describe the problem consistently
        error_message_lower = error_message.lower()
        assert "empty" in error_message_lower or "whitespace" in error_message_lower, \
            f"Error message should consistently describe the validation failure. Got: '{error_message}'"
        
        # Verify: Error message should be helpful
        # It should tell the user what's wrong, not just that validation failed
        assert "cannot" in error_message_lower or "must" in error_message_lower or "should" in error_message_lower, \
            f"Error message should be actionable/helpful. Got: '{error_message}'"
