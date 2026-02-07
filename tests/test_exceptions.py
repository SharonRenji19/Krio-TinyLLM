"""
Unit tests and property-based tests for custom exception classes.

Tests verify that all exception classes can be instantiated correctly,
contain descriptive messages, and follow the proper inheritance hierarchy.
"""

import pytest
from hypothesis import given, strategies as st
from src.exceptions import (
    MedicalExplainerError,
    ValidationError,
    AnalysisError,
    ModelError,
    GenerationError
)


class TestMedicalExplainerError:
    """Tests for base MedicalExplainerError exception."""
    
    def test_base_exception_creation(self):
        """Test that MedicalExplainerError can be created with a message."""
        error = MedicalExplainerError("Test error message")
        assert error.message == "Test error message"
        assert str(error) == "Test error message"
    
    def test_base_exception_is_exception(self):
        """Test that MedicalExplainerError inherits from Exception."""
        error = MedicalExplainerError("Test error")
        assert isinstance(error, Exception)
    
    def test_base_exception_can_be_raised(self):
        """Test that MedicalExplainerError can be raised and caught."""
        with pytest.raises(MedicalExplainerError) as exc_info:
            raise MedicalExplainerError("Test error")
        
        assert exc_info.value.message == "Test error"


class TestValidationError:
    """
    Tests for ValidationError exception.
    
    Validates: Requirement 9.1
    """
    
    def test_validation_error_creation(self):
        """Test that ValidationError can be created with a message."""
        error = ValidationError("Input cannot be empty")
        assert error.message == "Input cannot be empty"
        assert str(error) == "Input cannot be empty"
    
    def test_validation_error_inherits_from_base(self):
        """Test that ValidationError inherits from MedicalExplainerError."""
        error = ValidationError("Test error")
        assert isinstance(error, MedicalExplainerError)
        assert isinstance(error, Exception)
    
    def test_validation_error_can_be_raised(self):
        """Test that ValidationError can be raised and caught."""
        with pytest.raises(ValidationError) as exc_info:
            raise ValidationError("Input validation failed")
        
        assert exc_info.value.message == "Input validation failed"
    
    def test_validation_error_caught_as_base_exception(self):
        """Test that ValidationError can be caught as MedicalExplainerError."""
        with pytest.raises(MedicalExplainerError):
            raise ValidationError("Test error")
    
    def test_validation_error_descriptive_messages(self):
        """Test ValidationError with various descriptive messages."""
        error1 = ValidationError("Input cannot be empty or contain only whitespace")
        error2 = ValidationError("Input exceeds maximum length of 5000 characters")
        error3 = ValidationError("Input contains invalid characters")
        
        assert "empty" in error1.message
        assert "maximum length" in error2.message
        assert "invalid characters" in error3.message


class TestAnalysisError:
    """
    Tests for AnalysisError exception.
    
    Validates: Requirement 9.2
    """
    
    def test_analysis_error_creation(self):
        """Test that AnalysisError can be created with a message."""
        error = AnalysisError("Could not identify medical context")
        assert error.message == "Could not identify medical context"
        assert str(error) == "Could not identify medical context"
    
    def test_analysis_error_inherits_from_base(self):
        """Test that AnalysisError inherits from MedicalExplainerError."""
        error = AnalysisError("Test error")
        assert isinstance(error, MedicalExplainerError)
        assert isinstance(error, Exception)
    
    def test_analysis_error_can_be_raised(self):
        """Test that AnalysisError can be raised and caught."""
        with pytest.raises(AnalysisError) as exc_info:
            raise AnalysisError("Query analysis failed")
        
        assert exc_info.value.message == "Query analysis failed"
    
    def test_analysis_error_caught_as_base_exception(self):
        """Test that AnalysisError can be caught as MedicalExplainerError."""
        with pytest.raises(MedicalExplainerError):
            raise AnalysisError("Test error")
    
    def test_analysis_error_descriptive_messages(self):
        """Test AnalysisError with various descriptive messages."""
        error1 = AnalysisError("No medical entities identified in input")
        error2 = AnalysisError("Could not determine query intent")
        error3 = AnalysisError("Please rephrase your query with specific medical terms")
        
        assert "medical entities" in error1.message
        assert "intent" in error2.message
        assert "rephrase" in error3.message


class TestModelError:
    """
    Tests for ModelError exception.
    
    Validates: Requirement 9.3
    """
    
    def test_model_error_creation(self):
        """Test that ModelError can be created with a message."""
        error = ModelError("Model failed to load")
        assert error.message == "Model failed to load"
        assert str(error) == "Model failed to load"
    
    def test_model_error_inherits_from_base(self):
        """Test that ModelError inherits from MedicalExplainerError."""
        error = ModelError("Test error")
        assert isinstance(error, MedicalExplainerError)
        assert isinstance(error, Exception)
    
    def test_model_error_can_be_raised(self):
        """Test that ModelError can be raised and caught."""
        with pytest.raises(ModelError) as exc_info:
            raise ModelError("Model generation failed")
        
        assert exc_info.value.message == "Model generation failed"
    
    def test_model_error_caught_as_base_exception(self):
        """Test that ModelError can be caught as MedicalExplainerError."""
        with pytest.raises(MedicalExplainerError):
            raise ModelError("Test error")
    
    def test_model_error_descriptive_messages(self):
        """Test ModelError with various descriptive messages."""
        error1 = ModelError("Failed to load model from path: /models/tinyllama")
        error2 = ModelError("Model crashed during generation")
        error3 = ModelError("Model produced empty output")
        error4 = ModelError("CUDA out of memory error")
        
        assert "load model" in error1.message
        assert "crashed" in error2.message
        assert "empty output" in error3.message
        assert "memory" in error4.message


class TestGenerationError:
    """
    Tests for GenerationError exception.
    
    Validates: Requirement 9.4
    """
    
    def test_generation_error_creation(self):
        """Test that GenerationError can be created with a message."""
        error = GenerationError("Response is incomplete")
        assert error.message == "Response is incomplete"
        assert str(error) == "Response is incomplete"
    
    def test_generation_error_inherits_from_base(self):
        """Test that GenerationError inherits from MedicalExplainerError."""
        error = GenerationError("Test error")
        assert isinstance(error, MedicalExplainerError)
        assert isinstance(error, Exception)
    
    def test_generation_error_can_be_raised(self):
        """Test that GenerationError can be raised and caught."""
        with pytest.raises(GenerationError) as exc_info:
            raise GenerationError("Response validation failed")
        
        assert exc_info.value.message == "Response validation failed"
    
    def test_generation_error_caught_as_base_exception(self):
        """Test that GenerationError can be caught as MedicalExplainerError."""
        with pytest.raises(MedicalExplainerError):
            raise GenerationError("Test error")
    
    def test_generation_error_descriptive_messages(self):
        """Test GenerationError with various descriptive messages."""
        error1 = GenerationError("Response ends mid-sentence")
        error2 = GenerationError("Response contains harmful content")
        error3 = GenerationError("Response exceeds maximum length of 2000 characters")
        error4 = GenerationError("Response contains diagnostic claims")
        
        assert "mid-sentence" in error1.message
        assert "harmful" in error2.message
        assert "maximum length" in error3.message
        assert "diagnostic" in error4.message


class TestExceptionHierarchy:
    """Tests for exception inheritance hierarchy."""
    
    def test_all_exceptions_inherit_from_base(self):
        """Test that all custom exceptions inherit from MedicalExplainerError."""
        validation_error = ValidationError("test")
        analysis_error = AnalysisError("test")
        model_error = ModelError("test")
        generation_error = GenerationError("test")
        
        assert isinstance(validation_error, MedicalExplainerError)
        assert isinstance(analysis_error, MedicalExplainerError)
        assert isinstance(model_error, MedicalExplainerError)
        assert isinstance(generation_error, MedicalExplainerError)
    
    def test_all_exceptions_inherit_from_exception(self):
        """Test that all custom exceptions inherit from Exception."""
        validation_error = ValidationError("test")
        analysis_error = AnalysisError("test")
        model_error = ModelError("test")
        generation_error = GenerationError("test")
        
        assert isinstance(validation_error, Exception)
        assert isinstance(analysis_error, Exception)
        assert isinstance(model_error, Exception)
        assert isinstance(generation_error, Exception)
    
    def test_catch_all_with_base_exception(self):
        """Test that all custom exceptions can be caught with base exception."""
        exceptions = [
            ValidationError("validation"),
            AnalysisError("analysis"),
            ModelError("model"),
            GenerationError("generation")
        ]
        
        for exc in exceptions:
            with pytest.raises(MedicalExplainerError):
                raise exc
    
    def test_exception_types_are_distinct(self):
        """Test that exception types can be distinguished."""
        validation_error = ValidationError("test")
        analysis_error = AnalysisError("test")
        model_error = ModelError("test")
        generation_error = GenerationError("test")
        
        assert type(validation_error) != type(analysis_error)
        assert type(validation_error) != type(model_error)
        assert type(validation_error) != type(generation_error)
        assert type(analysis_error) != type(model_error)
        assert type(analysis_error) != type(generation_error)
        assert type(model_error) != type(generation_error)


# Property-Based Tests

class TestExceptionProperties:
    """Property-based tests for exception behavior."""
    
    @given(message=st.text(min_size=1, max_size=500))
    def test_validation_error_preserves_message(self, message: str):
        """
        Property: ValidationError always preserves the message passed to it.
        
        For any non-empty message string, ValidationError should store and
        return that exact message.
        """
        error = ValidationError(message)
        assert error.message == message
        assert str(error) == message
    
    @given(message=st.text(min_size=1, max_size=500))
    def test_analysis_error_preserves_message(self, message: str):
        """
        Property: AnalysisError always preserves the message passed to it.
        
        For any non-empty message string, AnalysisError should store and
        return that exact message.
        """
        error = AnalysisError(message)
        assert error.message == message
        assert str(error) == message
    
    @given(message=st.text(min_size=1, max_size=500))
    def test_model_error_preserves_message(self, message: str):
        """
        Property: ModelError always preserves the message passed to it.
        
        For any non-empty message string, ModelError should store and
        return that exact message.
        """
        error = ModelError(message)
        assert error.message == message
        assert str(error) == message
    
    @given(message=st.text(min_size=1, max_size=500))
    def test_generation_error_preserves_message(self, message: str):
        """
        Property: GenerationError always preserves the message passed to it.
        
        For any non-empty message string, GenerationError should store and
        return that exact message.
        """
        error = GenerationError(message)
        assert error.message == message
        assert str(error) == message
    
    @given(
        message=st.text(min_size=1, max_size=500),
        exception_type=st.sampled_from([
            ValidationError,
            AnalysisError,
            ModelError,
            GenerationError
        ])
    )
    def test_all_exceptions_can_be_raised_and_caught(
        self, 
        message: str, 
        exception_type: type
    ):
        """
        Property: All exception types can be raised and caught.
        
        For any message and any exception type, the exception should be
        raisable and catchable with proper message preservation.
        """
        with pytest.raises(exception_type) as exc_info:
            raise exception_type(message)
        
        assert exc_info.value.message == message
        assert isinstance(exc_info.value, MedicalExplainerError)
        assert isinstance(exc_info.value, Exception)
    
    @given(
        message=st.text(min_size=1, max_size=500),
        exception_type=st.sampled_from([
            ValidationError,
            AnalysisError,
            ModelError,
            GenerationError
        ])
    )
    def test_all_exceptions_caught_as_base_type(
        self, 
        message: str, 
        exception_type: type
    ):
        """
        Property: All exception types can be caught as MedicalExplainerError.
        
        For any message and any exception type, the exception should be
        catchable using the base MedicalExplainerError type.
        """
        with pytest.raises(MedicalExplainerError) as exc_info:
            raise exception_type(message)
        
        assert exc_info.value.message == message
        assert isinstance(exc_info.value, exception_type)
    
    @given(message=st.text(min_size=1, max_size=500))
    def test_exception_message_attribute_always_exists(self, message: str):
        """
        Property: All exceptions have a 'message' attribute.
        
        For any message, all exception types should have a 'message'
        attribute that contains the provided message.
        """
        exceptions = [
            ValidationError(message),
            AnalysisError(message),
            ModelError(message),
            GenerationError(message)
        ]
        
        for exc in exceptions:
            assert hasattr(exc, 'message')
            assert exc.message == message
    
    @given(
        message=st.text(min_size=1, max_size=500),
        exception_type=st.sampled_from([
            ValidationError,
            AnalysisError,
            ModelError,
            GenerationError
        ])
    )
    def test_exception_str_representation_equals_message(
        self, 
        message: str, 
        exception_type: type
    ):
        """
        Property: String representation of exception equals the message.
        
        For any message and exception type, str(exception) should return
        the exact message that was passed to the exception.
        """
        error = exception_type(message)
        assert str(error) == message
        assert str(error) == error.message


class TestExceptionUsageScenarios:
    """Tests for realistic exception usage scenarios."""
    
    def test_input_processor_validation_scenario(self):
        """Test ValidationError in input processing scenario."""
        def validate_input(user_input: str):
            if not user_input or user_input.strip() == "":
                raise ValidationError("Input cannot be empty or contain only whitespace")
            if len(user_input) > 5000:
                raise ValidationError("Input exceeds maximum length of 5000 characters")
        
        # Test empty input
        with pytest.raises(ValidationError) as exc_info:
            validate_input("")
        assert "empty" in exc_info.value.message
        
        # Test whitespace-only input
        with pytest.raises(ValidationError) as exc_info:
            validate_input("   ")
        assert "whitespace" in exc_info.value.message
        
        # Test too long input
        with pytest.raises(ValidationError) as exc_info:
            validate_input("x" * 5001)
        assert "maximum length" in exc_info.value.message
    
    def test_query_analyzer_scenario(self):
        """Test AnalysisError in query analysis scenario."""
        def analyze_query(entities: list, intent: str):
            if not entities and intent == "unknown":
                raise AnalysisError(
                    "Could not identify medical context. "
                    "Please rephrase your query with specific medical terms."
                )
        
        with pytest.raises(AnalysisError) as exc_info:
            analyze_query([], "unknown")
        assert "medical context" in exc_info.value.message
        assert "rephrase" in exc_info.value.message
    
    def test_model_loading_scenario(self):
        """Test ModelError in model loading scenario."""
        def load_model(model_path: str):
            if not model_path:
                raise ModelError("Model path cannot be empty")
            # Simulate model loading failure
            raise ModelError(f"Failed to load model from path: {model_path}")
        
        with pytest.raises(ModelError) as exc_info:
            load_model("/invalid/path")
        assert "Failed to load model" in exc_info.value.message
    
    def test_response_generation_scenario(self):
        """Test GenerationError in response generation scenario."""
        def validate_response(response: str):
            if not response:
                raise GenerationError("Model produced empty output")
            if len(response) > 2000:
                raise GenerationError("Response exceeds maximum length of 2000 characters")
            if not response.rstrip().endswith(('.', '!', '?')):
                raise GenerationError("Response ends mid-sentence")
        
        # Test empty response
        with pytest.raises(GenerationError) as exc_info:
            validate_response("")
        assert "empty" in exc_info.value.message
        
        # Test incomplete response
        with pytest.raises(GenerationError) as exc_info:
            validate_response("This is an incomplete")
        assert "mid-sentence" in exc_info.value.message
        
        # Test too long response (with proper ending to avoid mid-sentence error)
        with pytest.raises(GenerationError) as exc_info:
            validate_response("x" * 2001 + ".")
        assert "maximum length" in exc_info.value.message
