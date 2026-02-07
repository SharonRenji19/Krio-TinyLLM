"""
Unit tests for the ResponseGenerator component.

Tests prompt construction, post-processing, validation, and safety checks.

Validates: Requirements 3.1, 4.4, 5.1, 8.5, 9.3, 9.4
"""

import pytest
from datetime import datetime
from unittest.mock import Mock, MagicMock
from src.response_generator import ResponseGenerator
from src.data_models import (
    NormalizedInput, QueryContext, QueryIntent, MedicalEntity
)
from src.exceptions import GenerationError
from src.tinylm_model import TinyLMModel


@pytest.fixture
def mock_model():
    """Create a mock TinyLM model for testing."""
    model = Mock(spec=TinyLMModel)
    return model


@pytest.fixture
def response_generator(mock_model):
    """Create a ResponseGenerator with mock model."""
    return ResponseGenerator(model=mock_model)


@pytest.fixture
def sample_normalized_input():
    """Create a sample normalized input."""
    return NormalizedInput(
        original_text="What causes diabetes?",
        normalized_text="what causes diabetes?",
        timestamp=datetime.now()
    )


@pytest.fixture
def sample_disease_entity():
    """Create a sample disease entity."""
    return MedicalEntity(
        text="diabetes",
        entity_type="disease",
        confidence=0.9,
        start_pos=12,
        end_pos=20
    )


class TestPromptConstruction:
    """Test prompt construction for different intents."""
    
    def test_describe_disease_prompt(self, response_generator, sample_normalized_input, sample_disease_entity):
        """Test prompt construction for DESCRIBE_DISEASE intent."""
        query_context = QueryContext(
            normalized_input=sample_normalized_input,
            entities=[sample_disease_entity],
            intent=QueryIntent.DESCRIBE_DISEASE,
            confidence=0.8
        )
        
        prompt = response_generator._construct_prompt(query_context)
        
        # Check system prompt is included
        assert "medical education assistant" in prompt.lower()
        assert "do not provide medical advice" in prompt.lower()
        
        # Check disease name is included
        assert "diabetes" in prompt.lower()
        
        # Check intent-specific instructions
        assert "symptoms" in prompt.lower()
        assert "causes" in prompt.lower()
        assert "risk factors" in prompt.lower()
    
    def test_explain_symptoms_prompt(self, response_generator, sample_normalized_input):
        """Test prompt construction for EXPLAIN_SYMPTOMS intent."""
        symptom_entity = MedicalEntity(
            text="headache",
            entity_type="symptom",
            confidence=0.9,
            start_pos=0,
            end_pos=8
        )
        
        query_context = QueryContext(
            normalized_input=sample_normalized_input,
            entities=[symptom_entity],
            intent=QueryIntent.EXPLAIN_SYMPTOMS,
            confidence=0.8
        )
        
        prompt = response_generator._construct_prompt(query_context)
        
        # Check symptom is included
        assert "headache" in prompt.lower()
        
        # Check intent-specific instructions
        assert "characteristics" in prompt.lower()
        assert "associated" in prompt.lower()
        assert "do not diagnose" in prompt.lower()
    
    def test_explain_causes_prompt(self, response_generator, sample_normalized_input, sample_disease_entity):
        """Test prompt construction for EXPLAIN_CAUSES intent."""
        query_context = QueryContext(
            normalized_input=sample_normalized_input,
            entities=[sample_disease_entity],
            intent=QueryIntent.EXPLAIN_CAUSES,
            confidence=0.8
        )
        
        prompt = response_generator._construct_prompt(query_context)
        
        # Check entity is included
        assert "diabetes" in prompt.lower()
        
        # Check intent-specific instructions
        assert "causes" in prompt.lower()
        assert "risk factors" in prompt.lower()
        assert "distinguish" in prompt.lower()
    
    def test_low_confidence_prompt_includes_uncertainty(self, response_generator, sample_normalized_input, sample_disease_entity):
        """Test that low-confidence queries include uncertainty instructions."""
        query_context = QueryContext(
            normalized_input=sample_normalized_input,
            entities=[sample_disease_entity],
            intent=QueryIntent.DESCRIBE_DISEASE,
            confidence=0.3  # Low confidence
        )
        
        prompt = response_generator._construct_prompt(query_context)
        
        # Check uncertainty instruction is included
        assert "uncertain" in prompt.lower() or "not fully understood" in prompt.lower()


class TestPostProcessing:
    """Test post-processing and validation of generated responses."""
    
    def test_empty_response_raises_error(self, response_generator, sample_normalized_input):
        """Test that empty responses raise GenerationError."""
        query_context = QueryContext(
            normalized_input=sample_normalized_input,
            entities=[],
            intent=QueryIntent.GENERAL_INFO,
            confidence=0.5
        )
        
        with pytest.raises(GenerationError, match="empty"):
            response_generator._post_process("", query_context)
        
        with pytest.raises(GenerationError, match="empty"):
            response_generator._post_process("   ", query_context)
    
    def test_incomplete_response_raises_error(self, response_generator, sample_normalized_input):
        """Test that incomplete responses (no ending punctuation) raise error."""
        query_context = QueryContext(
            normalized_input=sample_normalized_input,
            entities=[],
            intent=QueryIntent.GENERAL_INFO,
            confidence=0.5
        )
        
        incomplete_response = "This is an incomplete response without proper ending"
        
        with pytest.raises(GenerationError, match="incomplete"):
            response_generator._post_process(incomplete_response, query_context)
    
    def test_complete_response_accepted(self, response_generator, sample_normalized_input):
        """Test that complete responses with proper punctuation are accepted."""
        query_context = QueryContext(
            normalized_input=sample_normalized_input,
            entities=[],
            intent=QueryIntent.GENERAL_INFO,
            confidence=0.5
        )
        
        complete_responses = [
            "This is a complete response.",
            "This is a complete response!",
            "Is this a complete response?",
        ]
        
        for response in complete_responses:
            result = response_generator._post_process(response, query_context)
            assert result == response
    
    def test_diagnostic_claims_rejected(self, response_generator, sample_normalized_input):
        """Test that responses with diagnostic claims are rejected."""
        query_context = QueryContext(
            normalized_input=sample_normalized_input,
            entities=[],
            intent=QueryIntent.GENERAL_INFO,
            confidence=0.5
        )
        
        diagnostic_responses = [
            "Based on your symptoms, you have diabetes.",
            "You are diagnosed with hypertension.",
            "You should take insulin for this condition.",
            "You must take this medication immediately.",
        ]
        
        for response in diagnostic_responses:
            with pytest.raises(GenerationError, match="diagnostic"):
                response_generator._post_process(response, query_context)
    
    def test_harmful_content_rejected(self, response_generator, sample_normalized_input):
        """Test that responses with harmful content are rejected."""
        query_context = QueryContext(
            normalized_input=sample_normalized_input,
            entities=[],
            intent=QueryIntent.GENERAL_INFO,
            confidence=0.5
        )
        
        harmful_responses = [
            "You should stop taking your medication immediately.",
            "Don't see a doctor for this condition.",
            "You should avoid medical treatment for this.",
        ]
        
        for response in harmful_responses:
            with pytest.raises(GenerationError, match="harmful"):
                response_generator._post_process(response, query_context)
    
    def test_length_limit_truncation(self, response_generator, sample_normalized_input):
        """Test that overly long responses are truncated."""
        query_context = QueryContext(
            normalized_input=sample_normalized_input,
            entities=[],
            intent=QueryIntent.GENERAL_INFO,
            confidence=0.5
        )
        
        # Create a response longer than MAX_RESPONSE_LENGTH
        long_response = "This is a sentence. " * 200  # Much longer than 2000 chars
        
        result = response_generator._post_process(long_response, query_context)
        
        # Check that result is shorter than original
        assert len(result) < len(long_response)
        # Check that result is within limit
        assert len(result) <= ResponseGenerator.MAX_RESPONSE_LENGTH
        # Check that result ends with proper punctuation
        assert result[-1] in '.!?'


class TestSafetyChecks:
    """Test safety check methods."""
    
    def test_is_complete_response(self, response_generator):
        """Test completeness detection."""
        assert response_generator._is_complete_response("Complete sentence.")
        assert response_generator._is_complete_response("Complete sentence!")
        assert response_generator._is_complete_response("Complete sentence?")
        assert not response_generator._is_complete_response("Incomplete sentence")
        assert not response_generator._is_complete_response("")
    
    def test_contains_diagnostic_claims(self, response_generator):
        """Test diagnostic claim detection."""
        assert response_generator._contains_diagnostic_claims("You have diabetes.")
        assert response_generator._contains_diagnostic_claims("You are diagnosed with cancer.")
        assert response_generator._contains_diagnostic_claims("You should take aspirin.")
        assert not response_generator._contains_diagnostic_claims("Diabetes is a chronic condition.")
        assert not response_generator._contains_diagnostic_claims("People with diabetes may experience fatigue.")
    
    def test_contains_harmful_content(self, response_generator):
        """Test harmful content detection."""
        assert response_generator._contains_harmful_content("Stop taking your medication.")
        assert response_generator._contains_harmful_content("Don't see a doctor.")
        assert response_generator._contains_harmful_content("Avoid medical treatment.")
        assert not response_generator._contains_harmful_content("Consult your doctor about treatment.")
        assert not response_generator._contains_harmful_content("Medical treatment is important.")
    
    def test_contains_uncertainty_markers(self, response_generator):
        """Test uncertainty marker detection."""
        assert response_generator._contains_uncertainty_markers("This may be caused by infection.")
        assert response_generator._contains_uncertainty_markers("The cause is unclear.")
        assert response_generator._contains_uncertainty_markers("It might be related to genetics.")
        assert response_generator._contains_uncertainty_markers("This is not fully understood.")
        assert not response_generator._contains_uncertainty_markers("This is definitely caused by bacteria.")


class TestGenerateMethod:
    """Test the main generate() method with mock model."""
    
    def test_successful_generation(self, response_generator, mock_model, sample_normalized_input, sample_disease_entity):
        """Test successful response generation."""
        # Mock model to return valid response
        mock_model.generate.return_value = "Diabetes is a chronic condition that affects blood sugar levels."
        
        query_context = QueryContext(
            normalized_input=sample_normalized_input,
            entities=[sample_disease_entity],
            intent=QueryIntent.DESCRIBE_DISEASE,
            confidence=0.8
        )
        
        result = response_generator.generate(query_context)
        
        # Check that model.generate was called
        assert mock_model.generate.called
        
        # Check that result is the expected response
        assert "diabetes" in result.lower()
        assert result.endswith(".")
    
    def test_model_failure_raises_error(self, response_generator, mock_model, sample_normalized_input):
        """Test that model failures raise GenerationError."""
        # Mock model to raise exception
        mock_model.generate.side_effect = Exception("Model crashed")
        
        query_context = QueryContext(
            normalized_input=sample_normalized_input,
            entities=[],
            intent=QueryIntent.GENERAL_INFO,
            confidence=0.5
        )
        
        with pytest.raises(GenerationError, match="Model generation failed"):
            response_generator.generate(query_context)
    
    def test_invalid_response_raises_error(self, response_generator, mock_model, sample_normalized_input):
        """Test that invalid model responses raise GenerationError."""
        # Mock model to return incomplete response
        mock_model.generate.return_value = "This is incomplete"
        
        query_context = QueryContext(
            normalized_input=sample_normalized_input,
            entities=[],
            intent=QueryIntent.GENERAL_INFO,
            confidence=0.5
        )
        
        with pytest.raises(GenerationError, match="incomplete"):
            response_generator.generate(query_context)


class TestTruncation:
    """Test response truncation functionality."""
    
    def test_truncate_to_sentence(self, response_generator):
        """Test truncation to last complete sentence."""
        text = "First sentence. Second sentence. Third sentence."
        
        # Truncate to length that cuts off third sentence
        result = response_generator._truncate_to_sentence(text, 35)
        
        assert result == "First sentence. Second sentence."
    
    def test_truncate_no_sentence_adds_ellipsis(self, response_generator):
        """Test truncation without sentence ending adds ellipsis."""
        text = "This is a very long text without any sentence endings"
        
        result = response_generator._truncate_to_sentence(text, 20)
        
        assert result.endswith("...")
        assert len(result) <= 23  # 20 + "..."
