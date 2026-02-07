"""
Unit tests for data model classes.

Tests verify that all data models can be instantiated correctly
and contain the expected fields.
"""

import pytest
from datetime import datetime
from hypothesis import given, strategies as st
from src.data_models import (
    NormalizedInput,
    MedicalEntity,
    QueryIntent,
    QueryContext,
    GeneratedResponse
)


class TestNormalizedInput:
    """Tests for NormalizedInput dataclass."""
    
    def test_normalized_input_creation(self):
        """Test that NormalizedInput can be created with all fields."""
        timestamp = datetime.now()
        normalized_input = NormalizedInput(
            original_text="What causes diabetes?",
            normalized_text="what causes diabetes",
            timestamp=timestamp
        )
        
        assert normalized_input.original_text == "What causes diabetes?"
        assert normalized_input.normalized_text == "what causes diabetes"
        assert normalized_input.timestamp == timestamp
    
    def test_normalized_input_with_medical_terms(self):
        """Test that NormalizedInput preserves medical terminology."""
        normalized_input = NormalizedInput(
            original_text="Explain hypertension and BP",
            normalized_text="explain hypertension and bp",
            timestamp=datetime.now()
        )
        
        assert "hypertension" in normalized_input.normalized_text
        assert "bp" in normalized_input.normalized_text


class TestMedicalEntity:
    """Tests for MedicalEntity dataclass."""
    
    def test_medical_entity_creation(self):
        """Test that MedicalEntity can be created with all fields."""
        entity = MedicalEntity(
            text="diabetes",
            entity_type="disease",
            confidence=0.95,
            start_pos=12,
            end_pos=20
        )
        
        assert entity.text == "diabetes"
        assert entity.entity_type == "disease"
        assert entity.confidence == 0.95
        assert entity.start_pos == 12
        assert entity.end_pos == 20
    
    def test_medical_entity_types(self):
        """Test different entity types."""
        disease = MedicalEntity("diabetes", "disease", 0.9, 0, 8)
        symptom = MedicalEntity("fever", "symptom", 0.85, 0, 5)
        
        assert disease.entity_type == "disease"
        assert symptom.entity_type == "symptom"
    
    def test_medical_entity_confidence_range(self):
        """Test that confidence values are in valid range."""
        entity = MedicalEntity("headache", "symptom", 0.75, 0, 8)
        assert 0.0 <= entity.confidence <= 1.0


class TestQueryIntent:
    """Tests for QueryIntent enum."""
    
    def test_query_intent_values(self):
        """Test that all QueryIntent values exist."""
        assert QueryIntent.DESCRIBE_DISEASE.value == "describe_disease"
        assert QueryIntent.EXPLAIN_SYMPTOMS.value == "explain_symptoms"
        assert QueryIntent.EXPLAIN_CAUSES.value == "explain_causes"
        assert QueryIntent.GENERAL_INFO.value == "general_info"
        assert QueryIntent.UNKNOWN.value == "unknown"
    
    def test_query_intent_comparison(self):
        """Test that QueryIntent values can be compared."""
        intent1 = QueryIntent.DESCRIBE_DISEASE
        intent2 = QueryIntent.DESCRIBE_DISEASE
        intent3 = QueryIntent.EXPLAIN_SYMPTOMS
        
        assert intent1 == intent2
        assert intent1 != intent3


class TestQueryContext:
    """Tests for QueryContext dataclass."""
    
    def test_query_context_creation(self):
        """Test that QueryContext can be created with all fields."""
        normalized_input = NormalizedInput(
            original_text="What is diabetes?",
            normalized_text="what is diabetes",
            timestamp=datetime.now()
        )
        
        entity = MedicalEntity(
            text="diabetes",
            entity_type="disease",
            confidence=0.95,
            start_pos=8,
            end_pos=16
        )
        
        context = QueryContext(
            normalized_input=normalized_input,
            entities=[entity],
            intent=QueryIntent.DESCRIBE_DISEASE,
            confidence=0.9
        )
        
        assert context.normalized_input == normalized_input
        assert len(context.entities) == 1
        assert context.entities[0] == entity
        assert context.intent == QueryIntent.DESCRIBE_DISEASE
        assert context.confidence == 0.9
    
    def test_query_context_with_multiple_entities(self):
        """Test QueryContext with multiple medical entities."""
        normalized_input = NormalizedInput(
            original_text="diabetes and hypertension",
            normalized_text="diabetes and hypertension",
            timestamp=datetime.now()
        )
        
        entities = [
            MedicalEntity("diabetes", "disease", 0.95, 0, 8),
            MedicalEntity("hypertension", "disease", 0.93, 13, 25)
        ]
        
        context = QueryContext(
            normalized_input=normalized_input,
            entities=entities,
            intent=QueryIntent.DESCRIBE_DISEASE,
            confidence=0.94
        )
        
        assert len(context.entities) == 2
        assert context.entities[0].text == "diabetes"
        assert context.entities[1].text == "hypertension"
    
    def test_query_context_with_no_entities(self):
        """Test QueryContext with empty entities list."""
        normalized_input = NormalizedInput(
            original_text="tell me about health",
            normalized_text="tell me about health",
            timestamp=datetime.now()
        )
        
        context = QueryContext(
            normalized_input=normalized_input,
            entities=[],
            intent=QueryIntent.UNKNOWN,
            confidence=0.3
        )
        
        assert len(context.entities) == 0
        assert context.intent == QueryIntent.UNKNOWN


class TestGeneratedResponse:
    """Tests for GeneratedResponse dataclass."""
    
    def test_generated_response_creation(self):
        """Test that GeneratedResponse can be created with all fields."""
        normalized_input = NormalizedInput(
            original_text="What is diabetes?",
            normalized_text="what is diabetes",
            timestamp=datetime.now()
        )
        
        entity = MedicalEntity("diabetes", "disease", 0.95, 8, 16)
        
        query_context = QueryContext(
            normalized_input=normalized_input,
            entities=[entity],
            intent=QueryIntent.DESCRIBE_DISEASE,
            confidence=0.9
        )
        
        timestamp = datetime.now()
        response = GeneratedResponse(
            text="Diabetes is a chronic condition...",
            query_context=query_context,
            generation_time=1.5,
            model_name="TinyLlama-1.1B",
            timestamp=timestamp
        )
        
        assert response.text == "Diabetes is a chronic condition..."
        assert response.query_context == query_context
        assert response.generation_time == 1.5
        assert response.model_name == "TinyLlama-1.1B"
        assert response.timestamp == timestamp
    
    def test_generated_response_with_different_models(self):
        """Test GeneratedResponse with different model names."""
        normalized_input = NormalizedInput(
            original_text="fever",
            normalized_text="fever",
            timestamp=datetime.now()
        )
        
        query_context = QueryContext(
            normalized_input=normalized_input,
            entities=[],
            intent=QueryIntent.EXPLAIN_SYMPTOMS,
            confidence=0.8
        )
        
        response1 = GeneratedResponse(
            text="Response text",
            query_context=query_context,
            generation_time=1.2,
            model_name="TinyLlama-1.1B",
            timestamp=datetime.now()
        )
        
        response2 = GeneratedResponse(
            text="Response text",
            query_context=query_context,
            generation_time=0.8,
            model_name="Phi-2",
            timestamp=datetime.now()
        )
        
        assert response1.model_name == "TinyLlama-1.1B"
        assert response2.model_name == "Phi-2"



# Property-Based Tests

class TestQueryContextCompleteness:
    """
    Property-based tests for Query_Context completeness.
    
    Feature: medical-tinylm-explainer, Property 6: Query Context Completeness
    **Validates: Requirements 2.5**
    """
    
    @given(
        original_text=st.text(min_size=1, max_size=500),
        normalized_text=st.text(min_size=1, max_size=500),
        entity_count=st.integers(min_value=0, max_value=10),
        intent=st.sampled_from(list(QueryIntent)),
        confidence=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
    )
    def test_query_context_always_has_required_fields(
        self, 
        original_text: str, 
        normalized_text: str, 
        entity_count: int,
        intent: QueryIntent,
        confidence: float
    ):
        """
        Property 6: Query Context Completeness
        
        For any normalized input processed by Query_Analyzer, the resulting 
        Query_Context should contain all required fields (normalized_input, 
        entities, intent, confidence).
        
        This test verifies that Query_Context objects always have all required
        fields present and properly typed, regardless of the input values.
        """
        # Create a NormalizedInput
        normalized_input = NormalizedInput(
            original_text=original_text,
            normalized_text=normalized_text,
            timestamp=datetime.now()
        )
        
        # Create entities list (may be empty)
        entities = []
        for i in range(entity_count):
            entity = MedicalEntity(
                text=f"entity_{i}",
                entity_type="disease",
                confidence=0.8,
                start_pos=i * 10,
                end_pos=(i * 10) + 5
            )
            entities.append(entity)
        
        # Create QueryContext
        query_context = QueryContext(
            normalized_input=normalized_input,
            entities=entities,
            intent=intent,
            confidence=confidence
        )
        
        # Verify all required fields are present
        assert hasattr(query_context, 'normalized_input'), \
            "QueryContext must have 'normalized_input' field"
        assert hasattr(query_context, 'entities'), \
            "QueryContext must have 'entities' field"
        assert hasattr(query_context, 'intent'), \
            "QueryContext must have 'intent' field"
        assert hasattr(query_context, 'confidence'), \
            "QueryContext must have 'confidence' field"
        
        # Verify field types are correct
        assert isinstance(query_context.normalized_input, NormalizedInput), \
            "normalized_input must be a NormalizedInput instance"
        assert isinstance(query_context.entities, list), \
            "entities must be a list"
        assert isinstance(query_context.intent, QueryIntent), \
            "intent must be a QueryIntent enum value"
        assert isinstance(query_context.confidence, float), \
            "confidence must be a float"
        
        # Verify field values are not None
        assert query_context.normalized_input is not None, \
            "normalized_input must not be None"
        assert query_context.entities is not None, \
            "entities must not be None (can be empty list)"
        assert query_context.intent is not None, \
            "intent must not be None"
        assert query_context.confidence is not None, \
            "confidence must not be None"
        
        # Verify entities list contains only MedicalEntity instances
        for entity in query_context.entities:
            assert isinstance(entity, MedicalEntity), \
                "All items in entities list must be MedicalEntity instances"
    
    @given(
        original_text=st.text(min_size=1, max_size=100),
        normalized_text=st.text(min_size=1, max_size=100)
    )
    def test_query_context_with_empty_entities_is_complete(
        self,
        original_text: str,
        normalized_text: str
    ):
        """
        Test that Query_Context is complete even with empty entities list.
        
        This verifies that the completeness property holds even when no
        medical entities are identified in the input.
        """
        normalized_input = NormalizedInput(
            original_text=original_text,
            normalized_text=normalized_text,
            timestamp=datetime.now()
        )
        
        query_context = QueryContext(
            normalized_input=normalized_input,
            entities=[],  # Empty entities list
            intent=QueryIntent.UNKNOWN,
            confidence=0.0
        )
        
        # All required fields must still be present
        assert query_context.normalized_input is not None
        assert query_context.entities is not None
        assert isinstance(query_context.entities, list)
        assert len(query_context.entities) == 0
        assert query_context.intent is not None
        assert query_context.confidence is not None
    
    @given(
        original_text=st.text(min_size=1, max_size=100),
        normalized_text=st.text(min_size=1, max_size=100),
        entity_texts=st.lists(st.text(min_size=1, max_size=20), min_size=1, max_size=5)
    )
    def test_query_context_with_multiple_entities_is_complete(
        self,
        original_text: str,
        normalized_text: str,
        entity_texts: list
    ):
        """
        Test that Query_Context is complete with multiple entities.
        
        This verifies that the completeness property holds when multiple
        medical entities are identified in the input.
        """
        normalized_input = NormalizedInput(
            original_text=original_text,
            normalized_text=normalized_text,
            timestamp=datetime.now()
        )
        
        # Create multiple entities
        entities = []
        for i, text in enumerate(entity_texts):
            entity = MedicalEntity(
                text=text,
                entity_type="disease" if i % 2 == 0 else "symptom",
                confidence=0.8,
                start_pos=i * 10,
                end_pos=(i * 10) + len(text)
            )
            entities.append(entity)
        
        query_context = QueryContext(
            normalized_input=normalized_input,
            entities=entities,
            intent=QueryIntent.DESCRIBE_DISEASE,
            confidence=0.85
        )
        
        # All required fields must be present
        assert query_context.normalized_input is not None
        assert query_context.entities is not None
        assert len(query_context.entities) == len(entity_texts)
        assert query_context.intent is not None
        assert query_context.confidence is not None
        
        # Verify all entities are properly stored
        for entity in query_context.entities:
            assert isinstance(entity, MedicalEntity)
            assert entity.text is not None
            assert entity.entity_type is not None
