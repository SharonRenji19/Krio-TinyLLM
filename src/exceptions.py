"""
Custom exceptions for the Medical TinyLM Explainer system.

This module defines exception classes for different types of errors that can occur
during the medical explanation pipeline.
"""


class MedicalExplainerError(Exception):
    """Base exception class for all Medical Explainer errors."""
    
    def __init__(self, message: str):
        """
        Initialize the exception with a message.
        
        Args:
            message: Descriptive error message
        """
        self.message = message
        super().__init__(self.message)


class ValidationError(MedicalExplainerError):
    """
    Exception raised when input validation fails.
    
    This exception is raised by the Input_Processor when user input
    fails validation checks (e.g., empty input, whitespace-only input,
    input exceeding maximum length).
    
    Validates: Requirement 9.1
    """
    
    def __init__(self, message: str):
        """
        Initialize ValidationError with a descriptive message.
        
        Args:
            message: Description of why input validation failed
        """
        super().__init__(message)


class AnalysisError(MedicalExplainerError):
    """
    Exception raised when query analysis fails.
    
    This exception is raised by the Query_Analyzer when it cannot extract
    meaningful medical context from the input (e.g., no medical entities
    identified, intent cannot be determined).
    
    Validates: Requirement 9.2
    """
    
    def __init__(self, message: str):
        """
        Initialize AnalysisError with a descriptive message.
        
        Args:
            message: Description of why query analysis failed
        """
        super().__init__(message)


class ModelError(MedicalExplainerError):
    """
    Exception raised when the TinyLM model fails.
    
    This exception is raised when the language model encounters errors
    during loading or generation (e.g., model fails to load, model crashes
    during generation, model produces empty output).
    
    Validates: Requirement 9.3
    """
    
    def __init__(self, message: str):
        """
        Initialize ModelError with a descriptive message.
        
        Args:
            message: Description of the model failure
        """
        super().__init__(message)


class GenerationError(MedicalExplainerError):
    """
    Exception raised when response generation fails validation.
    
    This exception is raised by the Response_Generator when the generated
    response fails quality checks (e.g., incomplete response, harmful content,
    response exceeds length limit).
    
    Validates: Requirement 9.4
    """
    
    def __init__(self, message: str):
        """
        Initialize GenerationError with a descriptive message.
        
        Args:
            message: Description of why response generation failed
        """
        super().__init__(message)
