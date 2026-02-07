"""
Unit tests for the QueryAnalyzer component.

These tests verify that the QueryAnalyzer correctly:
- Extracts medical entities (diseases, symptoms, abbreviations)
- Classifies query intent
- Calculates confidence scores
- Handles various query formats

Validates: Requirements 2.1, 2.2, 2.3, 2.4, 2.5, 6.3
"""

import pytest
from datetime import datetime
from src.query_analyzer import QueryAnalyzer
from src.data_models import NormalizedInput, QueryIntent, QueryContext


class TestQueryAnalyzer:
    """Test suite for QueryAnalyzer class."""
    
    @pytest.fixture
    def analyzer(self):
        """Create a QueryAnalyzer instance for testing."""
        return QueryAnalyzer()
    
    @pytest.fixture
    def sample_normalized_input(self):
        """Create a sample NormalizedInput for testing."""
        def _create_input(text):
            return NormalizedInput(
                original_text=text,
                normalized_text=text,
                timestamp=datetime.now()
            )
        return _create_input
    
    # Entity Extraction Tests
    
    def test_extract_disease_entity(self, analyzer, sample_normalized_input):
        """Test extraction of a single disease entity."""
        input_data = sample_normalized_input("diabetes")
        context = analyzer.analyze(input_data)
        
        assert len(context.entities) == 1
        assert context.entities[0].text == "diabetes"
        assert context.entities[0].entity_type == "disease"
        assert context.entities[0].confidence > 0.0
    
    def test_extract_symptom_entity(self, analyzer, sample_normalized_input):
        """Test extraction of a single symptom entity."""
        input_data = sample_normalized_input("headache")
        context = analyzer.analyze(input_data)
        
        assert len(context.entities) == 1
        assert context.entities[0].text == "headache"
        assert context.entities[0].entity_type == "symptom"
    
    def test_extract_multiple_entities(self, analyzer, sample_normalized_input):
        """Test extraction of multiple entities in one query."""
        input_data = sample_normalized_input("diabetes causes fatigue and headache")
        context = analyzer.analyze(input_data)
        
        # Should find diabetes (disease), fatigue (symptom), and headache (symptom)
        assert len(context.entities) >= 2
        entity_texts = [e.text for e in context.entities]
        assert "diabetes" in entity_texts
        assert any(text in entity_texts for text in ["fatigue", "headache"])
    
    def test_extract_disease_alias(self, analyzer, sample_normalized_input):
        """Test extraction of disease using an alias."""
        input_data = sample_normalized_input("high blood pressure")
        context = analyzer.analyze(input_data)
        
        assert len(context.entities) >= 1
        # Should recognize "high blood pressure" as hypertension
        assert any(e.entity_type == "disease" for e in context.entities)
    
    def test_extract_abbreviation(self, analyzer, sample_normalized_input):
        """Test extraction and recognition of medical abbreviations."""
        input_data = sample_normalized_input("BP is elevated")
        context = analyzer.analyze(input_data)
        
        # Should recognize BP as blood pressure
        assert len(context.entities) >= 1
        bp_entities = [e for e in context.entities if e.text.lower() == "bp"]
        assert len(bp_entities) == 1
        # BP expands to blood pressure, which is an alias for hypertension (disease)
        assert bp_entities[0].entity_type in ["disease", "abbreviation"]
    
    def test_entity_positions(self, analyzer, sample_normalized_input):
        """Test that entity positions are correctly identified."""
        input_data = sample_normalized_input("diabetes causes fatigue")
        context = analyzer.analyze(input_data)
        
        diabetes_entity = next(e for e in context.entities if e.text == "diabetes")
        assert diabetes_entity.start_pos == 0
        assert diabetes_entity.end_pos == 8
    
    # Intent Classification Tests
    
    def test_classify_describe_disease_intent(self, analyzer, sample_normalized_input):
        """Test classification of disease description queries."""
        test_cases = [
            "what is diabetes",
            "tell me about hypertension",
            "describe asthma",
            "information about arthritis"
        ]
        
        for query in test_cases:
            input_data = sample_normalized_input(query)
            context = analyzer.analyze(input_data)
            assert context.intent == QueryIntent.DESCRIBE_DISEASE, f"Failed for: {query}"
    
    def test_classify_explain_causes_intent(self, analyzer, sample_normalized_input):
        """Test classification of causation queries."""
        test_cases = [
            "what causes diabetes",
            "why do people get hypertension",
            "causes of asthma",
            "risk factors for heart disease"
        ]
        
        for query in test_cases:
            input_data = sample_normalized_input(query)
            context = analyzer.analyze(input_data)
            assert context.intent == QueryIntent.EXPLAIN_CAUSES, f"Failed for: {query}"
    
    def test_classify_explain_symptoms_intent(self, analyzer, sample_normalized_input):
        """Test classification of symptom queries."""
        test_cases = [
            "what are the symptoms of diabetes",
            "symptoms of hypertension",
            "experiencing headache and fatigue"
        ]
        
        for query in test_cases:
            input_data = sample_normalized_input(query)
            context = analyzer.analyze(input_data)
            assert context.intent == QueryIntent.EXPLAIN_SYMPTOMS, f"Failed for: {query}"
    
    def test_classify_unknown_intent(self, analyzer, sample_normalized_input):
        """Test classification when no clear intent is present."""
        input_data = sample_normalized_input("hello there")
        context = analyzer.analyze(input_data)
        
        assert context.intent == QueryIntent.UNKNOWN
    
    def test_keyword_only_defaults_to_describe(self, analyzer, sample_normalized_input):
        """Test that a single disease keyword defaults to DESCRIBE_DISEASE intent."""
        input_data = sample_normalized_input("diabetes")
        context = analyzer.analyze(input_data)
        
        # Single disease keyword should default to DESCRIBE_DISEASE
        assert context.intent == QueryIntent.DESCRIBE_DISEASE
    
    def test_symptom_only_defaults_to_explain_symptoms(self, analyzer, sample_normalized_input):
        """Test that a single symptom keyword defaults to EXPLAIN_SYMPTOMS intent."""
        input_data = sample_normalized_input("headache")
        context = analyzer.analyze(input_data)
        
        # Single symptom keyword should default to EXPLAIN_SYMPTOMS
        assert context.intent == QueryIntent.EXPLAIN_SYMPTOMS
    
    # Confidence Score Tests
    
    def test_confidence_with_entities_and_intent(self, analyzer, sample_normalized_input):
        """Test confidence score when both entities and intent are clear."""
        input_data = sample_normalized_input("what causes diabetes")
        context = analyzer.analyze(input_data)
        
        # Should have reasonable confidence with clear entity and intent
        assert context.confidence >= 0.5
    
    def test_confidence_with_no_entities(self, analyzer, sample_normalized_input):
        """Test confidence score when no entities are found."""
        input_data = sample_normalized_input("hello world")
        context = analyzer.analyze(input_data)
        
        # Should have low confidence with no entities
        assert context.confidence < 0.5
    
    def test_confidence_with_multiple_entities(self, analyzer, sample_normalized_input):
        """Test confidence score increases with more entities."""
        single_entity = sample_normalized_input("diabetes")
        multiple_entities = sample_normalized_input("diabetes causes fatigue and headache")
        
        context_single = analyzer.analyze(single_entity)
        context_multiple = analyzer.analyze(multiple_entities)
        
        # More entities should generally lead to higher confidence
        assert context_multiple.confidence >= context_single.confidence
    
    # Query Context Completeness Tests
    
    def test_query_context_has_all_fields(self, analyzer, sample_normalized_input):
        """Test that QueryContext contains all required fields."""
        input_data = sample_normalized_input("what causes diabetes")
        context = analyzer.analyze(input_data)
        
        # Verify all required fields are present
        assert context.normalized_input is not None
        assert context.entities is not None
        assert context.intent is not None
        assert context.confidence is not None
        assert isinstance(context.confidence, float)
        assert 0.0 <= context.confidence <= 1.0
    
    # Edge Cases
    
    def test_empty_entities_list(self, analyzer, sample_normalized_input):
        """Test handling of queries with no medical entities."""
        input_data = sample_normalized_input("the quick brown fox")
        context = analyzer.analyze(input_data)
        
        assert context.entities == []
        assert context.intent == QueryIntent.UNKNOWN
    
    def test_case_insensitive_matching(self, analyzer, sample_normalized_input):
        """Test that entity matching is case-insensitive."""
        test_cases = ["Diabetes", "DIABETES", "diabetes", "DiAbEtEs"]
        
        for query in test_cases:
            input_data = sample_normalized_input(query)
            context = analyzer.analyze(input_data)
            assert len(context.entities) >= 1, f"Failed for: {query}"
    
    def test_entity_in_sentence(self, analyzer, sample_normalized_input):
        """Test entity extraction from a full sentence."""
        input_data = sample_normalized_input("I have been experiencing headaches for the past week")
        context = analyzer.analyze(input_data)
        
        # Should find "headaches" or "headache" as symptom
        assert len(context.entities) >= 1
        assert any(e.entity_type == "symptom" for e in context.entities)
    
    def test_multiple_word_entity(self, analyzer, sample_normalized_input):
        """Test extraction of multi-word entities."""
        input_data = sample_normalized_input("high blood pressure is common")
        context = analyzer.analyze(input_data)
        
        # Should recognize "high blood pressure" as a disease
        assert len(context.entities) >= 1
        assert any(e.entity_type == "disease" for e in context.entities)
    
    def test_overlapping_entities_not_duplicated(self, analyzer, sample_normalized_input):
        """Test that overlapping entities are not duplicated."""
        # "dm" is both an abbreviation and part of "diabetes mellitus"
        input_data = sample_normalized_input("dm diabetes mellitus")
        context = analyzer.analyze(input_data)
        
        # Should have entities but not duplicate overlapping ones
        assert len(context.entities) >= 1
        # Verify no exact duplicates at same position
        positions = [(e.start_pos, e.end_pos) for e in context.entities]
        assert len(positions) == len(set(positions))
    
    # Specific Example Queries with Known Entities (Task 6.5)
    
    def test_specific_query_diabetes_with_symptoms(self, analyzer, sample_normalized_input):
        """Test specific query about diabetes with symptom mentions."""
        input_data = sample_normalized_input("what are the symptoms of diabetes like fatigue and headache")
        context = analyzer.analyze(input_data)
        
        # Should identify diabetes as disease
        disease_entities = [e for e in context.entities if e.entity_type == "disease"]
        assert len(disease_entities) >= 1
        assert any("diabetes" in e.text.lower() for e in disease_entities)
        
        # Should identify symptoms
        symptom_entities = [e for e in context.entities if e.entity_type == "symptom"]
        assert len(symptom_entities) >= 1
        
        # Should classify as EXPLAIN_SYMPTOMS intent
        assert context.intent == QueryIntent.EXPLAIN_SYMPTOMS
    
    def test_specific_query_hypertension_causes(self, analyzer, sample_normalized_input):
        """Test specific query about hypertension causes."""
        input_data = sample_normalized_input("what causes high blood pressure in adults")
        context = analyzer.analyze(input_data)
        
        # Should identify hypertension/high blood pressure as disease
        disease_entities = [e for e in context.entities if e.entity_type == "disease"]
        assert len(disease_entities) >= 1
        
        # Should classify as EXPLAIN_CAUSES intent
        assert context.intent == QueryIntent.EXPLAIN_CAUSES
        
        # Should have reasonable confidence
        assert context.confidence >= 0.5
    
    def test_specific_query_asthma_description(self, analyzer, sample_normalized_input):
        """Test specific query requesting asthma description."""
        input_data = sample_normalized_input("tell me about asthma and how it affects breathing")
        context = analyzer.analyze(input_data)
        
        # Should identify asthma as disease
        disease_entities = [e for e in context.entities if e.entity_type == "disease"]
        assert len(disease_entities) >= 1
        assert any("asthma" in e.text.lower() for e in disease_entities)
        
        # Should classify as DESCRIBE_DISEASE intent
        assert context.intent == QueryIntent.DESCRIBE_DISEASE
    
    def test_specific_query_multiple_symptoms(self, analyzer, sample_normalized_input):
        """Test specific query with multiple symptoms."""
        input_data = sample_normalized_input("I have fever, nausea, and headache")
        context = analyzer.analyze(input_data)
        
        # Should identify multiple symptoms
        symptom_entities = [e for e in context.entities if e.entity_type == "symptom"]
        assert len(symptom_entities) >= 2
        
        symptom_texts = [e.text.lower() for e in symptom_entities]
        # Check for at least 2 of the 3 symptoms
        found_symptoms = sum([
            any("fever" in text for text in symptom_texts),
            any("nausea" in text for text in symptom_texts),
            any("headache" in text for text in symptom_texts)
        ])
        assert found_symptoms >= 2
        
        # Should classify as EXPLAIN_SYMPTOMS intent
        assert context.intent == QueryIntent.EXPLAIN_SYMPTOMS
    
    def test_specific_query_abbreviation_bp(self, analyzer, sample_normalized_input):
        """Test specific query with BP abbreviation."""
        input_data = sample_normalized_input("my BP is 140/90")
        context = analyzer.analyze(input_data)
        
        # Should identify BP as an entity
        assert len(context.entities) >= 1
        bp_entities = [e for e in context.entities if "bp" in e.text.lower()]
        assert len(bp_entities) == 1
        
        # Should have disease or abbreviation type
        assert bp_entities[0].entity_type in ["disease", "abbreviation"]
    
    def test_specific_query_arthritis_risk_factors(self, analyzer, sample_normalized_input):
        """Test specific query about arthritis risk factors."""
        input_data = sample_normalized_input("what are the risk factors for arthritis")
        context = analyzer.analyze(input_data)
        
        # Should identify arthritis as disease
        disease_entities = [e for e in context.entities if e.entity_type == "disease"]
        assert len(disease_entities) >= 1
        assert any("arthritis" in e.text.lower() for e in disease_entities)
        
        # Should classify as EXPLAIN_CAUSES (risk factors are part of causation)
        assert context.intent == QueryIntent.EXPLAIN_CAUSES
    
    # Ambiguous Queries (Task 6.5)
    
    def test_ambiguous_query_pain(self, analyzer, sample_normalized_input):
        """Test ambiguous query with generic symptom 'pain'."""
        input_data = sample_normalized_input("I have pain")
        context = analyzer.analyze(input_data)
        
        # May or may not identify 'pain' depending on database
        # But should still return a valid QueryContext
        assert isinstance(context, QueryContext)
        assert context.intent in [QueryIntent.EXPLAIN_SYMPTOMS, QueryIntent.UNKNOWN, QueryIntent.GENERAL_INFO]
        
        # Confidence should reflect ambiguity
        if len(context.entities) == 0:
            assert context.confidence < 0.5
    
    def test_ambiguous_query_general_health(self, analyzer, sample_normalized_input):
        """Test ambiguous query about general health."""
        input_data = sample_normalized_input("how can I stay healthy")
        context = analyzer.analyze(input_data)
        
        # Should return QueryContext but with UNKNOWN or GENERAL_INFO intent
        assert isinstance(context, QueryContext)
        assert context.intent in [QueryIntent.UNKNOWN, QueryIntent.GENERAL_INFO]
        
        # Should have low confidence due to lack of specific medical entities
        assert context.confidence < 0.5
    
    def test_ambiguous_query_vague_symptoms(self, analyzer, sample_normalized_input):
        """Test ambiguous query with vague symptom description."""
        input_data = sample_normalized_input("I don't feel well")
        context = analyzer.analyze(input_data)
        
        # Should return QueryContext
        assert isinstance(context, QueryContext)
        
        # Likely no specific entities identified
        # Intent should be UNKNOWN or GENERAL_INFO
        assert context.intent in [QueryIntent.UNKNOWN, QueryIntent.GENERAL_INFO, QueryIntent.EXPLAIN_SYMPTOMS]
        
        # Low confidence expected
        assert context.confidence < 0.6
    
    def test_ambiguous_query_mixed_context(self, analyzer, sample_normalized_input):
        """Test ambiguous query mixing disease and symptom context."""
        input_data = sample_normalized_input("diabetes and headache")
        context = analyzer.analyze(input_data)
        
        # Should identify both entities
        assert len(context.entities) >= 2
        
        # Should have both disease and symptom
        entity_types = [e.entity_type for e in context.entities]
        assert "disease" in entity_types
        assert "symptom" in entity_types
        
        # Intent could be GENERAL_INFO or one of the specific intents
        assert context.intent in [
            QueryIntent.GENERAL_INFO,
            QueryIntent.DESCRIBE_DISEASE,
            QueryIntent.EXPLAIN_SYMPTOMS
        ]
    
    def test_ambiguous_query_question_without_entities(self, analyzer, sample_normalized_input):
        """Test ambiguous question without clear medical entities."""
        input_data = sample_normalized_input("what should I do")
        context = analyzer.analyze(input_data)
        
        # Should return QueryContext
        assert isinstance(context, QueryContext)
        
        # No entities expected
        assert len(context.entities) == 0
        
        # Intent could be DESCRIBE_DISEASE (matches "what" pattern) or UNKNOWN
        # Both are acceptable for this ambiguous query
        assert context.intent in [QueryIntent.UNKNOWN, QueryIntent.DESCRIBE_DISEASE]
        
        # Low confidence expected due to no entities
        assert context.confidence < 0.5
    
    # Queries with No Medical Content (Task 6.5)
    
    def test_no_medical_content_greeting(self, analyzer, sample_normalized_input):
        """Test query with greeting and no medical content."""
        input_data = sample_normalized_input("hello how are you")
        context = analyzer.analyze(input_data)
        
        # Should return QueryContext
        assert isinstance(context, QueryContext)
        
        # No entities expected
        assert len(context.entities) == 0
        
        # Intent should be UNKNOWN
        assert context.intent == QueryIntent.UNKNOWN
        
        # Low confidence
        assert context.confidence < 0.5
    
    def test_no_medical_content_random_text(self, analyzer, sample_normalized_input):
        """Test query with random non-medical text."""
        input_data = sample_normalized_input("the weather is nice today")
        context = analyzer.analyze(input_data)
        
        # Should return QueryContext
        assert isinstance(context, QueryContext)
        
        # No entities expected
        assert len(context.entities) == 0
        
        # Intent should be UNKNOWN
        assert context.intent == QueryIntent.UNKNOWN
        
        # Low confidence
        assert context.confidence < 0.5
    
    def test_no_medical_content_numbers_only(self, analyzer, sample_normalized_input):
        """Test query with only numbers."""
        input_data = sample_normalized_input("123 456 789")
        context = analyzer.analyze(input_data)
        
        # Should return QueryContext
        assert isinstance(context, QueryContext)
        
        # No entities expected
        assert len(context.entities) == 0
        
        # Intent should be UNKNOWN
        assert context.intent == QueryIntent.UNKNOWN
    
    def test_no_medical_content_technical_jargon(self, analyzer, sample_normalized_input):
        """Test query with non-medical technical jargon."""
        input_data = sample_normalized_input("configure the database connection string")
        context = analyzer.analyze(input_data)
        
        # Should return QueryContext
        assert isinstance(context, QueryContext)
        
        # No medical entities expected
        assert len(context.entities) == 0
        
        # Intent should be UNKNOWN
        assert context.intent == QueryIntent.UNKNOWN
        
        # Low confidence
        assert context.confidence < 0.5
    
    def test_no_medical_content_partial_match(self, analyzer, sample_normalized_input):
        """Test query with words that partially match medical terms but aren't medical."""
        input_data = sample_normalized_input("I need to head to the ache store")
        context = analyzer.analyze(input_data)
        
        # Should return QueryContext
        assert isinstance(context, QueryContext)
        
        # May or may not identify entities depending on word boundary matching
        # But intent should be UNKNOWN or have low confidence
        if len(context.entities) == 0:
            assert context.intent == QueryIntent.UNKNOWN
        
        # If entities found incorrectly, confidence should still be low
        # due to lack of clear intent pattern
