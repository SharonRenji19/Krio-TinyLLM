"""
Medical Explainer orchestrator for the Medical TinyLM Explainer system.

This module provides the MedicalExplainer class that orchestrates the complete
pipeline: Input Processing -> Query Analysis -> Response Generation.
It handles errors from each component and provides user-friendly error messages.

Validates: Requirements 7.1, 7.2, 7.3, 7.4, 9.1, 9.2, 9.5, 10.5
"""

from datetime import datetime
from typing import Optional
from src.input_processor import InputProcessor
from src.query_analyzer import QueryAnalyzer
from src.response_generator import ResponseGenerator
from src.tinylm_model import TinyLMModel
from src.exceptions import (
    ValidationError,
    AnalysisError,
    ModelError,
    GenerationError,
    MedicalExplainerError
)
from src.logging_config import get_logger

logger = get_logger(__name__)


class MedicalExplainer:
    """
    Main orchestrator for the Medical TinyLM Explainer system.
    
    The MedicalExplainer coordinates the complete pipeline:
    1. Input Processing: Validates and normalizes user input
    2. Query Analysis: Extracts medical entities and intent
    3. Response Generation: Generates medical explanations using TinyLM
    
    It handles errors from each component and provides user-friendly error
    messages. All errors are logged with timestamps and details for debugging.
    
    Validates: Requirements 7.1, 7.2, 7.3, 7.4, 9.1, 9.2, 9.5, 10.5
    """
    
    def __init__(self, model_path: str, device: str = "cpu"):
        """
        Initialize the MedicalExplainer with all pipeline components.
        
        This method initializes:
        - InputProcessor for input validation and normalization
        - QueryAnalyzer for entity extraction and intent classification
        - TinyLMModel for language model inference
        - ResponseGenerator for prompt construction and response generation
        
        Args:
            model_path: Path to pre-trained TinyLM model (HuggingFace model ID
                       or local path). Examples: "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                       "microsoft/phi-2"
            device: Device to run model on ("cpu", "cuda", "mps"). Default is "cpu"
        
        Raises:
            ModelError: If model fails to load during initialization
            
        Validates: Requirements 7.1, 7.2
        """
        logger.info(f"Initializing MedicalExplainer with model: {model_path}")
        
        try:
            # Initialize components
            self.input_processor = InputProcessor()
            self.query_analyzer = QueryAnalyzer()
            self.model = TinyLMModel(model_path=model_path, device=device)
            self.response_generator = ResponseGenerator(model=self.model)
            
            logger.info("MedicalExplainer initialized successfully")
            
        except ModelError as e:
            # Model loading error - log and re-raise with user-friendly message
            error_msg = f"Failed to initialize Medical Explainer: {str(e)}"
            logger.error(error_msg)
            raise ModelError(
                "Failed to load the language model. Please check the model path "
                "and ensure the model files are accessible."
            )
        except Exception as e:
            # Unexpected error during initialization
            error_msg = f"Unexpected error during initialization: {str(e)}"
            logger.error(error_msg)
            raise MedicalExplainerError(
                "Failed to initialize Medical Explainer due to an unexpected error."
            )
    
    def explain(self, user_input: str) -> str:
        """
        Main entry point for generating medical explanations.
        
        This method orchestrates the complete pipeline:
        1. Process and validate input using InputProcessor
        2. Analyze query to extract entities and intent using QueryAnalyzer
        3. Generate response using ResponseGenerator and TinyLM
        
        Errors from each component are caught, logged, and converted to
        user-friendly error messages.
        
        Args:
            user_input: Raw user input (keyword, sentence, or paragraph)
            
        Returns:
            Generated medical explanation or user-friendly error message
            
        Validates: Requirements 7.3, 7.4, 9.1, 9.2, 9.5, 10.5
        """
        timestamp = datetime.now()
        logger.info(f"Processing user query: '{user_input[:100]}...'")
        
        try:
            # Step 1: Process and validate input
            try:
                normalized_input = self.input_processor.process(user_input)
                logger.debug(f"Input processed: '{normalized_input.normalized_text}'")
            except ValidationError as e:
                # Input validation failed - log and return user-friendly message
                self._log_error("ValidationError", str(e), user_input, timestamp)
                return self._format_error_message(
                    "Input Validation Error",
                    str(e),
                    timestamp
                )
            
            # Step 2: Analyze query to extract entities and intent
            try:
                query_context = self.query_analyzer.analyze(normalized_input)
                logger.debug(
                    f"Query analyzed: intent={query_context.intent.value}, "
                    f"entities={len(query_context.entities)}, "
                    f"confidence={query_context.confidence:.2f}"
                )
            except AnalysisError as e:
                # Query analysis failed - log and return user-friendly message
                self._log_error("AnalysisError", str(e), user_input, timestamp)
                return self._format_error_message(
                    "Query Analysis Error",
                    str(e),
                    timestamp
                )
            except Exception as e:
                # Unexpected error during analysis
                self._log_error("AnalysisError", str(e), user_input, timestamp)
                return self._format_error_message(
                    "Query Analysis Error",
                    "Failed to analyze your query. Please try rephrasing.",
                    timestamp
                )
            
            # Check if we have enough context to generate a response
            # If no medical entities were identified, we cannot provide meaningful
            # medical information, regardless of whether an intent pattern was matched
            if not query_context.entities:
                # No medical context identified - request clarification
                clarification_msg = (
                    "I couldn't identify any medical terms or context in your query. "
                    "Please rephrase your question with specific medical terms, "
                    "such as disease names, symptoms, or medical conditions."
                )
                self._log_error(
                    "AnalysisError",
                    "No medical context identified",
                    user_input,
                    timestamp
                )
                return self._format_error_message(
                    "Clarification Needed",
                    clarification_msg,
                    timestamp
                )
            
            # Step 3: Generate response using TinyLM
            try:
                response = self.response_generator.generate(query_context)
                logger.info("Response generated successfully")
                return response
            except GenerationError as e:
                # Response generation failed validation - log and return user-friendly message
                self._log_error("GenerationError", str(e), user_input, timestamp)
                return self._format_error_message(
                    "Response Generation Error",
                    "The generated response did not meet quality standards. "
                    "Please try rephrasing your query or ask a different question.",
                    timestamp
                )
            except ModelError as e:
                # Model failed during generation - log and return user-friendly message
                self._log_error("ModelError", str(e), user_input, timestamp)
                return self._format_error_message(
                    "Model Error",
                    "The language model encountered an error while generating a response. "
                    "Please try again.",
                    timestamp
                )
            except Exception as e:
                # Unexpected error during generation
                self._log_error("GenerationError", str(e), user_input, timestamp)
                return self._format_error_message(
                    "Response Generation Error",
                    "An unexpected error occurred while generating the response. "
                    "Please try again.",
                    timestamp
                )
        
        except Exception as e:
            # Catch-all for any unexpected errors in the pipeline
            self._log_error("UnexpectedError", str(e), user_input, timestamp)
            return self._format_error_message(
                "System Error",
                "An unexpected error occurred. Please try again.",
                timestamp
            )
    
    def _log_error(
        self,
        error_type: str,
        error_message: str,
        user_input: str,
        timestamp: datetime
    ) -> None:
        """
        Log error with timestamp and details for debugging.
        
        This method logs errors in a structured format that includes:
        - Error type and message
        - Timestamp
        - User input (sanitized)
        - Component where error occurred
        
        Args:
            error_type: Type of error (ValidationError, AnalysisError, etc.)
            error_message: Detailed error message
            user_input: Original user input (will be truncated if too long)
            timestamp: When the error occurred
            
        Validates: Requirements 9.5
        """
        # Sanitize user input (truncate if too long)
        sanitized_input = user_input[:200] if len(user_input) > 200 else user_input
        
        # Log error with all details
        logger.error(
            f"{error_type}: {error_message} | "
            f"Timestamp: {timestamp.isoformat()} | "
            f"Input: '{sanitized_input}'"
        )
    
    def _format_error_message(
        self,
        error_title: str,
        error_description: str,
        timestamp: datetime
    ) -> str:
        """
        Format a user-friendly error message.
        
        This method creates a consistent error message format that provides
        helpful information to the user without exposing internal details.
        
        Args:
            error_title: Brief title describing the error type
            error_description: User-friendly description of the error
            timestamp: When the error occurred
            
        Returns:
            Formatted error message string
        """
        return (
            f"Error: {error_title}\n\n"
            f"{error_description}\n\n"
            f"Timestamp: {timestamp.strftime('%Y-%m-%d %H:%M:%S')}"
        )
    
    def __repr__(self) -> str:
        """String representation of the MedicalExplainer."""
        return (
            f"MedicalExplainer(model={self.model.model_path}, "
            f"device={self.model.device})"
        )
