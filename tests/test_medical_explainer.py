"""
Unit tests for the MedicalExplainer orchestrator.

These tests verify that the MedicalExplainer correctly orchestrates the
pipeline and handles errors from each component appropriately.

Validates: Requirements 7.1, 7.2, 7.3, 7.4, 9.1, 9.2, 9.5, 10.5
"""

import pytest
from unittest.mock import Mock, MagicMock, patch
from datetime import datetime
from src.medical_explainer import MedicalExplainer
from src.data_models import NormalizedInput, QueryContext, QueryIntent, MedicalEntity
from src.exceptions import ValidationError, AnalysisError, ModelError, GenerationError


class TestMedicalExplainerInitialization:
    """Test MedicalExplainer initialization."""
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_successful_initialization(self, mock_model_class):
        """Test successful initialization of MedicalExplainer."""
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        # Act
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        # Assert
        assert explainer.input_processor is not None
        assert explainer.query_analyzer is not None
        assert explainer.model is not None
        assert explainer.response_generator is not None
        mock_model_class.assert_called_once_with(model_path="test-model", device="cpu")
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_initialization_with_model_error(self, mock_model_class):
        """Test initialization fails gracefully when model loading fails."""
        # Arrange
        mock_model_class.side_effect = ModelError("Model not found")
        
        # Act & Assert
        with pytest.raises(ModelError) as exc_info:
            MedicalExplainer(model_path="invalid-model", device="cpu")
        
        assert "Failed to load the language model" in str(exc_info.value)


class TestMedicalExplainerPipeline:
    """Test MedicalExplainer pipeline execution."""
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_successful_pipeline_execution(self, mock_model_class):
        """Test successful execution through complete pipeline."""
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        # Mock the pipeline components
        mock_normalized = NormalizedInput(
            original_text="diabetes",
            normalized_text="diabetes",
            timestamp=datetime.now()
        )
        explainer.input_processor.process = Mock(return_value=mock_normalized)
        
        mock_entity = MedicalEntity(
            text="diabetes",
            entity_type="disease",
            confidence=0.9,
            start_pos=0,
            end_pos=8
        )
        mock_context = QueryContext(
            normalized_input=mock_normalized,
            entities=[mock_entity],
            intent=QueryIntent.DESCRIBE_DISEASE,
            confidence=0.8
        )
        explainer.query_analyzer.analyze = Mock(return_value=mock_context)
        
        expected_response = "Diabetes is a chronic condition..."
        explainer.response_generator.generate = Mock(return_value=expected_response)
        
        # Act
        result = explainer.explain("diabetes")
        
        # Assert
        assert result == expected_response
        explainer.input_processor.process.assert_called_once_with("diabetes")
        explainer.query_analyzer.analyze.assert_called_once_with(mock_normalized)
        explainer.response_generator.generate.assert_called_once_with(mock_context)
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_validation_error_handling(self, mock_model_class):
        """Test handling of ValidationError from InputProcessor."""
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        explainer.input_processor.process = Mock(
            side_effect=ValidationError("Input cannot be empty or contain only whitespace")
        )
        
        # Act
        result = explainer.explain("   ")
        
        # Assert
        assert "Error: Input Validation Error" in result
        assert "Input cannot be empty or contain only whitespace" in result
        assert "Timestamp:" in result
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_analysis_error_handling(self, mock_model_class):
        """Test handling of AnalysisError from QueryAnalyzer."""
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        mock_normalized = NormalizedInput(
            original_text="test input",
            normalized_text="test input",
            timestamp=datetime.now()
        )
        explainer.input_processor.process = Mock(return_value=mock_normalized)
        explainer.query_analyzer.analyze = Mock(
            side_effect=AnalysisError("Cannot analyze query")
        )
        
        # Act
        result = explainer.explain("test input")
        
        # Assert
        assert "Error: Query Analysis Error" in result
        assert "Cannot analyze query" in result
        assert "Timestamp:" in result
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_clarification_request_for_no_medical_context(self, mock_model_class):
        """Test clarification request when no medical context is identified."""
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        mock_normalized = NormalizedInput(
            original_text="hello world",
            normalized_text="hello world",
            timestamp=datetime.now()
        )
        explainer.input_processor.process = Mock(return_value=mock_normalized)
        
        # Query context with no entities and unknown intent
        mock_context = QueryContext(
            normalized_input=mock_normalized,
            entities=[],
            intent=QueryIntent.UNKNOWN,
            confidence=0.2
        )
        explainer.query_analyzer.analyze = Mock(return_value=mock_context)
        
        # Act
        result = explainer.explain("hello world")
        
        # Assert
        assert "Error: Clarification Needed" in result
        assert "couldn't identify any medical terms" in result
        assert "Please rephrase your question" in result
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_generation_error_handling(self, mock_model_class):
        """Test handling of GenerationError from ResponseGenerator."""
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        mock_normalized = NormalizedInput(
            original_text="diabetes",
            normalized_text="diabetes",
            timestamp=datetime.now()
        )
        explainer.input_processor.process = Mock(return_value=mock_normalized)
        
        mock_entity = MedicalEntity(
            text="diabetes",
            entity_type="disease",
            confidence=0.9,
            start_pos=0,
            end_pos=8
        )
        mock_context = QueryContext(
            normalized_input=mock_normalized,
            entities=[mock_entity],
            intent=QueryIntent.DESCRIBE_DISEASE,
            confidence=0.8
        )
        explainer.query_analyzer.analyze = Mock(return_value=mock_context)
        
        explainer.response_generator.generate = Mock(
            side_effect=GenerationError("Response is incomplete")
        )
        
        # Act
        result = explainer.explain("diabetes")
        
        # Assert
        assert "Error: Response Generation Error" in result
        assert "did not meet quality standards" in result
        assert "Timestamp:" in result
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_model_error_handling(self, mock_model_class):
        """Test handling of ModelError during generation."""
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        mock_normalized = NormalizedInput(
            original_text="diabetes",
            normalized_text="diabetes",
            timestamp=datetime.now()
        )
        explainer.input_processor.process = Mock(return_value=mock_normalized)
        
        mock_entity = MedicalEntity(
            text="diabetes",
            entity_type="disease",
            confidence=0.9,
            start_pos=0,
            end_pos=8
        )
        mock_context = QueryContext(
            normalized_input=mock_normalized,
            entities=[mock_entity],
            intent=QueryIntent.DESCRIBE_DISEASE,
            confidence=0.8
        )
        explainer.query_analyzer.analyze = Mock(return_value=mock_context)
        
        explainer.response_generator.generate = Mock(
            side_effect=ModelError("Model crashed")
        )
        
        # Act
        result = explainer.explain("diabetes")
        
        # Assert
        assert "Error: Model Error" in result
        assert "language model encountered an error" in result
        assert "Timestamp:" in result
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_unexpected_error_handling(self, mock_model_class):
        """Test handling of unexpected errors during pipeline execution."""
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        mock_normalized = NormalizedInput(
            original_text="diabetes",
            normalized_text="diabetes",
            timestamp=datetime.now()
        )
        explainer.input_processor.process = Mock(return_value=mock_normalized)
        
        # Simulate unexpected error
        explainer.query_analyzer.analyze = Mock(
            side_effect=RuntimeError("Unexpected error")
        )
        
        # Act
        result = explainer.explain("diabetes")
        
        # Assert
        assert "Error: Query Analysis Error" in result
        assert "Failed to analyze your query" in result
        assert "Timestamp:" in result


class TestMedicalExplainerErrorLogging:
    """Test error logging functionality."""
    
    @patch('src.medical_explainer.TinyLMModel')
    @patch('src.medical_explainer.logger')
    def test_error_logging_with_details(self, mock_logger, mock_model_class):
        """Test that errors are logged with timestamp and details."""
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        explainer.input_processor.process = Mock(
            side_effect=ValidationError("Input is invalid")
        )
        
        # Act
        result = explainer.explain("   ")
        
        # Assert
        # Check that error was logged
        assert mock_logger.error.called
        error_call = mock_logger.error.call_args[0][0]
        assert "ValidationError" in error_call
        assert "Input is invalid" in error_call
        assert "Timestamp:" in error_call
        assert "Input:" in error_call
    
    @patch('src.medical_explainer.TinyLMModel')
    @patch('src.medical_explainer.logger')
    def test_error_logging_sanitizes_long_input(self, mock_logger, mock_model_class):
        """Test that long user input is truncated in error logs."""
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        # Create a very long input
        long_input = "a" * 300
        explainer.input_processor.process = Mock(
            side_effect=ValidationError("Input is invalid")
        )
        
        # Act
        result = explainer.explain(long_input)
        
        # Assert
        # Check that logged input is truncated
        assert mock_logger.error.called
        error_call = mock_logger.error.call_args[0][0]
        # The logged input should be truncated to 200 characters
        assert len(error_call) < len(long_input) + 100  # Some buffer for other text


class TestMedicalExplainerIntegration:
    """
    Integration tests with real components (except model).
    
    These tests verify end-to-end pipeline execution with real InputProcessor
    and QueryAnalyzer components, mocking only the TinyLM model. They test
    various input formats, intents, and error propagation scenarios.
    
    Validates: Requirements 7.3, 7.4, 9.1, 9.2, 10.5
    """
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_integration_with_real_components(self, mock_model_class):
        """Test integration with real InputProcessor and QueryAnalyzer."""
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        # Mock only the response generator
        expected_response = "Diabetes is a chronic metabolic disorder..."
        explainer.response_generator.generate = Mock(return_value=expected_response)
        
        # Act - use real input processor and query analyzer
        result = explainer.explain("what causes diabetes")
        
        # Assert
        assert result == expected_response
        # Verify that the query was processed through real components
        assert explainer.response_generator.generate.called
        call_args = explainer.response_generator.generate.call_args[0][0]
        assert isinstance(call_args, QueryContext)
        assert call_args.intent == QueryIntent.EXPLAIN_CAUSES
        assert len(call_args.entities) > 0
        assert call_args.entities[0].text == "diabetes"
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_integration_empty_input_validation(self, mock_model_class):
        """Test integration with real InputProcessor for empty input."""
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        # Act - use real input processor
        result = explainer.explain("   ")
        
        # Assert
        assert "Error: Input Validation Error" in result
        assert "Input cannot be empty or contain only whitespace" in result
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_integration_no_medical_context(self, mock_model_class):
        """Test integration with real components for non-medical input."""
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        # Act - use real components
        result = explainer.explain("hello world")
        
        # Assert
        assert "Error: Clarification Needed" in result
        assert "couldn't identify any medical terms" in result
    
    # ========================================================================
    # End-to-End Pipeline Tests with Various Input Formats
    # ========================================================================
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_e2e_keyword_input_format(self, mock_model_class):
        """
        Test end-to-end pipeline with keyword input format.
        
        Validates: Requirements 1.1, 7.3, 7.4, 10.5
        """
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        expected_response = "Hypertension, also known as high blood pressure, is a condition..."
        explainer.response_generator.generate = Mock(return_value=expected_response)
        
        # Act - keyword input
        result = explainer.explain("hypertension")
        
        # Assert
        assert result == expected_response
        call_args = explainer.response_generator.generate.call_args[0][0]
        assert isinstance(call_args, QueryContext)
        assert len(call_args.entities) > 0
        assert call_args.entities[0].text == "hypertension"
        assert call_args.entities[0].entity_type == "disease"
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_e2e_sentence_input_format(self, mock_model_class):
        """
        Test end-to-end pipeline with sentence input format.
        
        Validates: Requirements 1.2, 7.3, 7.4, 10.5
        """
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        expected_response = "Asthma symptoms include wheezing, shortness of breath..."
        explainer.response_generator.generate = Mock(return_value=expected_response)
        
        # Act - sentence input
        result = explainer.explain("what are the symptoms of asthma")
        
        # Assert
        assert result == expected_response
        call_args = explainer.response_generator.generate.call_args[0][0]
        assert isinstance(call_args, QueryContext)
        assert call_args.intent == QueryIntent.EXPLAIN_SYMPTOMS
        assert len(call_args.entities) > 0
        # Find asthma entity
        asthma_entities = [e for e in call_args.entities if e.text == "asthma"]
        assert len(asthma_entities) > 0
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_e2e_paragraph_input_format(self, mock_model_class):
        """
        Test end-to-end pipeline with paragraph input format.
        
        Validates: Requirements 1.3, 7.3, 7.4, 10.5
        """
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        expected_response = "Based on the symptoms you described, headaches and fatigue..."
        explainer.response_generator.generate = Mock(return_value=expected_response)
        
        # Act - paragraph input
        paragraph_input = (
            "I have been experiencing severe headaches for the past week. "
            "I also feel constant fatigue and have trouble concentrating. "
            "The headaches are worse in the morning."
        )
        result = explainer.explain(paragraph_input)
        
        # Assert
        assert result == expected_response
        call_args = explainer.response_generator.generate.call_args[0][0]
        assert isinstance(call_args, QueryContext)
        # Should identify headache and fatigue as symptoms
        entity_texts = [e.text for e in call_args.entities]
        assert "headache" in entity_texts or "headaches" in entity_texts
        assert "fatigue" in entity_texts
    
    # ========================================================================
    # End-to-End Pipeline Tests with Various Intents
    # ========================================================================
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_e2e_describe_disease_intent(self, mock_model_class):
        """
        Test end-to-end pipeline with DESCRIBE_DISEASE intent.
        
        Validates: Requirements 2.3, 3.1, 7.3, 7.4, 10.5
        """
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        expected_response = "Arthritis is an inflammatory condition affecting joints..."
        explainer.response_generator.generate = Mock(return_value=expected_response)
        
        # Act
        result = explainer.explain("tell me about arthritis")
        
        # Assert
        assert result == expected_response
        call_args = explainer.response_generator.generate.call_args[0][0]
        assert call_args.intent == QueryIntent.DESCRIBE_DISEASE
        assert any(e.text == "arthritis" for e in call_args.entities)
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_e2e_explain_symptoms_intent(self, mock_model_class):
        """
        Test end-to-end pipeline with EXPLAIN_SYMPTOMS intent.
        
        Validates: Requirements 2.3, 4.1, 7.3, 7.4, 10.5
        """
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        expected_response = "Fever is an elevated body temperature that indicates..."
        explainer.response_generator.generate = Mock(return_value=expected_response)
        
        # Act
        result = explainer.explain("what are the symptoms of fever")
        
        # Assert
        assert result == expected_response
        call_args = explainer.response_generator.generate.call_args[0][0]
        assert call_args.intent == QueryIntent.EXPLAIN_SYMPTOMS
        assert any(e.text == "fever" for e in call_args.entities)
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_e2e_explain_causes_intent(self, mock_model_class):
        """
        Test end-to-end pipeline with EXPLAIN_CAUSES intent.
        
        Validates: Requirements 2.3, 5.1, 7.3, 7.4, 10.5
        """
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        expected_response = "Diabetes can be caused by genetic factors, obesity..."
        explainer.response_generator.generate = Mock(return_value=expected_response)
        
        # Act
        result = explainer.explain("why do people get diabetes")
        
        # Assert
        assert result == expected_response
        call_args = explainer.response_generator.generate.call_args[0][0]
        assert call_args.intent == QueryIntent.EXPLAIN_CAUSES
        assert any(e.text == "diabetes" for e in call_args.entities)
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_e2e_general_info_intent(self, mock_model_class):
        """
        Test end-to-end pipeline with GENERAL_INFO intent.
        
        Validates: Requirements 2.3, 7.3, 7.4, 10.5
        """
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        expected_response = "Diabetes and hypertension are often related conditions..."
        explainer.response_generator.generate = Mock(return_value=expected_response)
        
        # Act - query with multiple entities but no clear intent pattern
        result = explainer.explain("diabetes and hypertension")
        
        # Assert
        assert result == expected_response
        call_args = explainer.response_generator.generate.call_args[0][0]
        # Should have multiple entities
        assert len(call_args.entities) >= 2
        entity_texts = [e.text for e in call_args.entities]
        assert "diabetes" in entity_texts
        assert "hypertension" in entity_texts
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_e2e_medical_abbreviation_handling(self, mock_model_class):
        """
        Test end-to-end pipeline with medical abbreviations.
        
        Validates: Requirements 6.3, 7.3, 7.4, 10.5
        """
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        expected_response = "Blood pressure (BP) is the force of blood against artery walls..."
        explainer.response_generator.generate = Mock(return_value=expected_response)
        
        # Act - use medical abbreviation
        result = explainer.explain("what causes high BP")
        
        # Assert
        assert result == expected_response
        call_args = explainer.response_generator.generate.call_args[0][0]
        # Should recognize BP abbreviation
        assert len(call_args.entities) > 0
        # BP should be recognized as an entity
        assert any("bp" in e.text.lower() for e in call_args.entities)
    
    # ========================================================================
    # Error Propagation Tests
    # ========================================================================
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_error_propagation_validation_error(self, mock_model_class):
        """
        Test error propagation from InputProcessor (ValidationError).
        
        Validates: Requirements 9.1, 10.5
        """
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        # Act - empty input should trigger ValidationError
        result = explainer.explain("")
        
        # Assert - error should propagate and be formatted properly
        assert "Error: Input Validation Error" in result
        assert "Input cannot be empty" in result
        assert "Timestamp:" in result
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_error_propagation_analysis_error(self, mock_model_class):
        """
        Test error propagation from QueryAnalyzer (no medical context).
        
        Validates: Requirements 9.2, 10.5
        """
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        # Act - non-medical input should trigger clarification request
        result = explainer.explain("the quick brown fox jumps over the lazy dog")
        
        # Assert - should request clarification
        assert "Error: Clarification Needed" in result
        assert "couldn't identify any medical terms" in result
        assert "Please rephrase" in result
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_error_propagation_generation_error(self, mock_model_class):
        """
        Test error propagation from ResponseGenerator (GenerationError).
        
        Validates: Requirements 9.3, 9.4, 10.5
        """
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        # Mock response generator to raise GenerationError
        explainer.response_generator.generate = Mock(
            side_effect=GenerationError("Response is incomplete")
        )
        
        # Act
        result = explainer.explain("diabetes")
        
        # Assert - error should propagate and be formatted properly
        assert "Error: Response Generation Error" in result
        assert "did not meet quality standards" in result
        assert "Timestamp:" in result
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_error_propagation_model_error(self, mock_model_class):
        """
        Test error propagation from TinyLM model (ModelError).
        
        Validates: Requirements 9.3, 10.5
        """
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        # Mock response generator to raise ModelError
        explainer.response_generator.generate = Mock(
            side_effect=ModelError("Model crashed during generation")
        )
        
        # Act
        result = explainer.explain("diabetes")
        
        # Assert - error should propagate and be formatted properly
        assert "Error: Model Error" in result
        assert "language model encountered an error" in result
        assert "Timestamp:" in result
    
    # ========================================================================
    # Complex Integration Scenarios
    # ========================================================================
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_e2e_multiple_entities_in_query(self, mock_model_class):
        """
        Test end-to-end pipeline with multiple medical entities.
        
        Validates: Requirements 2.4, 7.3, 7.4, 10.5
        """
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        expected_response = "Diabetes and hypertension often occur together..."
        explainer.response_generator.generate = Mock(return_value=expected_response)
        
        # Act - query with multiple entities
        result = explainer.explain("what is the relationship between diabetes and hypertension")
        
        # Assert
        assert result == expected_response
        call_args = explainer.response_generator.generate.call_args[0][0]
        # Should identify both entities
        assert len(call_args.entities) >= 2
        entity_texts = [e.text for e in call_args.entities]
        assert "diabetes" in entity_texts
        assert "hypertension" in entity_texts
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_e2e_mixed_diseases_and_symptoms(self, mock_model_class):
        """
        Test end-to-end pipeline with both diseases and symptoms.
        
        Validates: Requirements 2.1, 2.2, 2.4, 7.3, 7.4, 10.5
        """
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        expected_response = "Diabetes can cause symptoms including fatigue and headache..."
        explainer.response_generator.generate = Mock(return_value=expected_response)
        
        # Act - query with disease and symptoms
        result = explainer.explain("does diabetes cause fatigue and headache")
        
        # Assert
        assert result == expected_response
        call_args = explainer.response_generator.generate.call_args[0][0]
        # Should identify disease and symptoms
        entity_types = [e.entity_type for e in call_args.entities]
        assert "disease" in entity_types
        assert "symptom" in entity_types
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_e2e_input_with_special_characters(self, mock_model_class):
        """
        Test end-to-end pipeline with special characters in input.
        
        Validates: Requirements 1.5, 7.3, 7.4, 10.5
        """
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        expected_response = "Type 2 diabetes is a metabolic disorder..."
        explainer.response_generator.generate = Mock(return_value=expected_response)
        
        # Act - input with special characters
        result = explainer.explain("What's type-2 diabetes?")
        
        # Assert
        assert result == expected_response
        call_args = explainer.response_generator.generate.call_args[0][0]
        # Should still identify diabetes
        assert len(call_args.entities) > 0
        assert any("diabetes" in e.text for e in call_args.entities)
    
    @patch('src.medical_explainer.TinyLMModel')
    def test_e2e_case_insensitive_entity_matching(self, mock_model_class):
        """
        Test end-to-end pipeline with various case formats.
        
        Validates: Requirements 2.1, 7.3, 7.4, 10.5
        """
        # Arrange
        mock_model_instance = Mock()
        mock_model_class.return_value = mock_model_instance
        
        explainer = MedicalExplainer(model_path="test-model", device="cpu")
        
        expected_response = "Diabetes is a chronic condition..."
        explainer.response_generator.generate = Mock(return_value=expected_response)
        
        # Act - test different case formats
        test_inputs = [
            "DIABETES",
            "Diabetes",
            "diabetes",
            "DiAbEtEs"
        ]
        
        for input_text in test_inputs:
            result = explainer.explain(input_text)
            
            # Assert - all should work
            assert result == expected_response
            call_args = explainer.response_generator.generate.call_args[0][0]
            assert len(call_args.entities) > 0
            assert any("diabetes" in e.text.lower() for e in call_args.entities)
