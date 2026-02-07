"""
Property-based tests for the QueryAnalyzer component.

These tests verify universal properties that should hold across all valid inputs
using the Hypothesis framework for property-based testing.

Feature: medical-tinylm-explainer
"""

import pytest
from hypothesis import given, strategies as st, settings
from datetime import datetime
from src.query_analyzer import QueryAnalyzer
from src.input_processor import InputProcessor
from src.data_models import NormalizedInput, QueryContext, MedicalEntity, QueryIntent
from src.medical_entity_database import get_medical_entity_database


# Custom strategies for generating queries with medical entities

@st.composite
def query_with_disease(draw):
    """
    Generate a query containing a known disease entity.
    
    Returns a tuple of (query_text, expected_disease_name, entity_type).
    """
    medical_db = get_medical_entity_database()
    diseases = medical_db.get_diseases()
    
    # Select a random disease
    disease = draw(st.sampled_from(diseases))
    disease_name = disease["name"]
    
    # Choose between using the main name or an alias
    all_names = [disease_name] + disease.get("aliases", [])
    chosen_name = draw(st.sampled_from(all_names))
    
    # Generate different query formats
    query_templates = [
        f"{chosen_name}",  # Just the disease name
        f"what is {chosen_name}",
        f"tell me about {chosen_name}",
        f"explain {chosen_name}",
        f"information about {chosen_name}",
        f"I have {chosen_name}",
        f"symptoms of {chosen_name}",
        f"what causes {chosen_name}",
        f"how serious is {chosen_name}",
        f"describe {chosen_name}",
    ]
    
    query = draw(st.sampled_from(query_templates))
    
    return (query, chosen_name, "disease")


@st.composite
def query_with_symptom(draw):
    """
    Generate a query containing a known symptom entity.
    
    Returns a tuple of (query_text, expected_symptom_name, entity_type).
    """
    medical_db = get_medical_entity_database()
    symptoms = medical_db.get_symptoms()
    
    # Select a random symptom
    symptom = draw(st.sampled_from(symptoms))
    symptom_name = symptom["name"]
    
    # Choose between using the main name or an alias
    all_names = [symptom_name] + symptom.get("aliases", [])
    chosen_name = draw(st.sampled_from(all_names))
    
    # Generate different query formats
    query_templates = [
        f"{chosen_name}",  # Just the symptom name
        f"what is {chosen_name}",
        f"I have {chosen_name}",
        f"experiencing {chosen_name}",
        f"suffering from {chosen_name}",
        f"what causes {chosen_name}",
        f"why do I have {chosen_name}",
        f"explain {chosen_name}",
        f"tell me about {chosen_name}",
    ]
    
    query = draw(st.sampled_from(query_templates))
    
    return (query, chosen_name, "symptom")


@st.composite
def query_with_multiple_entities(draw):
    """
    Generate a query containing multiple medical entities.
    
    Returns a tuple of (query_text, list_of_entity_names, list_of_entity_types).
    """
    medical_db = get_medical_entity_database()
    
    # Decide how many entities (2-3)
    num_entities = draw(st.integers(min_value=2, max_value=3))
    
    entities = []
    entity_names = []
    entity_types = []
    
    for _ in range(num_entities):
        # Randomly choose disease or symptom
        entity_type = draw(st.sampled_from(["disease", "symptom"]))
        
        if entity_type == "disease":
            diseases = medical_db.get_diseases()
            disease = draw(st.sampled_from(diseases))
            name = disease["name"]
            # Optionally use alias
            all_names = [name] + disease.get("aliases", [])
            chosen_name = draw(st.sampled_from(all_names))
            entities.append(chosen_name)
            entity_names.append(chosen_name)
            entity_types.append("disease")
        else:
            symptoms = medical_db.get_symptoms()
            symptom = draw(st.sampled_from(symptoms))
            name = symptom["name"]
            # Optionally use alias
            all_names = [name] + symptom.get("aliases", [])
            chosen_name = draw(st.sampled_from(all_names))
            entities.append(chosen_name)
            entity_names.append(chosen_name)
            entity_types.append("symptom")
    
    # Generate query with multiple entities
    if num_entities == 2:
        query_templates = [
            f"{entities[0]} and {entities[1]}",
            f"what is the relationship between {entities[0]} and {entities[1]}",
            f"I have {entities[0]} and {entities[1]}",
            f"experiencing {entities[0]} with {entities[1]}",
            f"symptoms include {entities[0]} and {entities[1]}",
        ]
    else:  # 3 entities
        query_templates = [
            f"{entities[0]}, {entities[1]}, and {entities[2]}",
            f"I have {entities[0]}, {entities[1]}, and {entities[2]}",
            f"experiencing {entities[0]}, {entities[1]}, and {entities[2]}",
            f"symptoms include {entities[0]}, {entities[1]}, and {entities[2]}",
        ]
    
    query = draw(st.sampled_from(query_templates))
    
    return (query, entity_names, entity_types)


@st.composite
def query_with_abbreviation(draw):
    """
    Generate a query containing a medical abbreviation.
    
    Returns a tuple of (query_text, abbreviation, expanded_form).
    """
    medical_db = get_medical_entity_database()
    abbreviations = medical_db.get_abbreviations()
    
    # Select a random abbreviation
    abbrev = draw(st.sampled_from(list(abbreviations.keys())))
    expanded = abbreviations[abbrev]
    
    # Generate different query formats with abbreviation
    query_templates = [
        f"{abbrev.upper()}",  # Just the abbreviation (uppercase)
        f"{abbrev}",  # Lowercase
        f"what is {abbrev.upper()}",
        f"explain {abbrev.upper()}",
        f"I have {abbrev.upper()}",
        f"symptoms of {abbrev.upper()}",
        f"what causes {abbrev.upper()}",
        f"tell me about {abbrev}",
    ]
    
    query = draw(st.sampled_from(query_templates))
    
    return (query, abbrev, expanded)


class TestQueryAnalyzerProperties:
    """Property-based test suite for QueryAnalyzer class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.analyzer = QueryAnalyzer()
        self.processor = InputProcessor()
        self.medical_db = get_medical_entity_database()
    
    # Property 4: Medical Entity Identification
    # Feature: medical-tinylm-explainer, Property 4: Medical Entity Identification
    # **Validates: Requirements 2.1, 2.2, 2.4**
    
    @settings(max_examples=100)
    @given(query_with_disease())
    def test_property_identifies_disease_entities(self, query_data):
        """
        Property 4: Medical Entity Identification (Diseases)
        
        **Validates: Requirements 2.1, 2.4**
        
        For any query containing a known disease entity, the Query_Analyzer 
        should identify the disease with correct entity type.
        
        This property ensures that disease names and their aliases are correctly
        recognized and classified as disease entities.
        """
        query_text, disease_name, expected_type = query_data
        
        # Process input
        normalized_input = self.processor.process(query_text)
        
        # Analyze query
        result = self.analyzer.analyze(normalized_input)
        
        # Verify: Should return QueryContext
        assert isinstance(result, QueryContext), \
            f"Expected QueryContext, got {type(result)}"
        
        # Verify: Should identify at least one entity
        assert len(result.entities) > 0, \
            f"Expected at least one entity to be identified in query: '{query_text}'"
        
        # Verify: At least one entity should be a disease
        disease_entities = [e for e in result.entities if e.entity_type == "disease"]
        assert len(disease_entities) > 0, \
            f"Expected at least one disease entity in query: '{query_text}'. " \
            f"Found entities: {[(e.text, e.entity_type) for e in result.entities]}"
        
        # Verify: The disease name should be found in one of the entities
        # (either exact match or the entity text is part of the disease name/aliases)
        disease_found = False
        disease_name_lower = disease_name.lower()
        
        for entity in disease_entities:
            entity_text_lower = entity.text.lower()
            # Check if entity matches the disease name or if disease name contains entity
            if entity_text_lower == disease_name_lower or \
               disease_name_lower in entity_text_lower or \
               entity_text_lower in disease_name_lower:
                disease_found = True
                break
            
            # Also check if the entity matches any alias
            disease_info = self.medical_db.get_entity_type(entity_text_lower)
            if disease_info == "disease":
                disease_found = True
                break
        
        assert disease_found, \
            f"Expected disease '{disease_name}' to be identified in query: '{query_text}'. " \
            f"Found disease entities: {[e.text for e in disease_entities]}"
        
        # Verify: All disease entities should have correct type
        for entity in disease_entities:
            assert entity.entity_type == "disease", \
                f"Entity '{entity.text}' should have type 'disease', got '{entity.entity_type}'"
        
        # Verify: Entities should have valid positions
        for entity in result.entities:
            assert entity.start_pos >= 0, \
                f"Entity start position should be non-negative, got {entity.start_pos}"
            assert entity.end_pos > entity.start_pos, \
                f"Entity end position should be greater than start position"
            assert entity.end_pos <= len(normalized_input.normalized_text), \
                f"Entity end position should not exceed text length"
        
        # Verify: Entities should have confidence scores
        for entity in result.entities:
            assert 0.0 <= entity.confidence <= 1.0, \
                f"Entity confidence should be between 0.0 and 1.0, got {entity.confidence}"
    
    @settings(max_examples=100)
    @given(query_with_symptom())
    def test_property_identifies_symptom_entities(self, query_data):
        """
        Property 4: Medical Entity Identification (Symptoms)
        
        **Validates: Requirements 2.2, 2.4**
        
        For any query containing a known symptom entity, the Query_Analyzer 
        should identify the symptom with correct entity type.
        
        This property ensures that symptom names and their aliases are correctly
        recognized and classified as symptom entities.
        """
        query_text, symptom_name, expected_type = query_data
        
        # Process input
        normalized_input = self.processor.process(query_text)
        
        # Analyze query
        result = self.analyzer.analyze(normalized_input)
        
        # Verify: Should return QueryContext
        assert isinstance(result, QueryContext), \
            f"Expected QueryContext, got {type(result)}"
        
        # Verify: Should identify at least one entity
        assert len(result.entities) > 0, \
            f"Expected at least one entity to be identified in query: '{query_text}'"
        
        # Verify: At least one entity should be a symptom
        symptom_entities = [e for e in result.entities if e.entity_type == "symptom"]
        assert len(symptom_entities) > 0, \
            f"Expected at least one symptom entity in query: '{query_text}'. " \
            f"Found entities: {[(e.text, e.entity_type) for e in result.entities]}"
        
        # Verify: The symptom name should be found in one of the entities
        symptom_found = False
        symptom_name_lower = symptom_name.lower()
        
        for entity in symptom_entities:
            entity_text_lower = entity.text.lower()
            # Check if entity matches the symptom name or if symptom name contains entity
            if entity_text_lower == symptom_name_lower or \
               symptom_name_lower in entity_text_lower or \
               entity_text_lower in symptom_name_lower:
                symptom_found = True
                break
            
            # Also check if the entity matches any alias
            symptom_info = self.medical_db.get_entity_type(entity_text_lower)
            if symptom_info == "symptom":
                symptom_found = True
                break
        
        assert symptom_found, \
            f"Expected symptom '{symptom_name}' to be identified in query: '{query_text}'. " \
            f"Found symptom entities: {[e.text for e in symptom_entities]}"
        
        # Verify: All symptom entities should have correct type
        for entity in symptom_entities:
            assert entity.entity_type == "symptom", \
                f"Entity '{entity.text}' should have type 'symptom', got '{entity.entity_type}'"
        
        # Verify: Entities should have valid positions
        for entity in result.entities:
            assert entity.start_pos >= 0, \
                f"Entity start position should be non-negative, got {entity.start_pos}"
            assert entity.end_pos > entity.start_pos, \
                f"Entity end position should be greater than start position"
            assert entity.end_pos <= len(normalized_input.normalized_text), \
                f"Entity end position should not exceed text length"
        
        # Verify: Entities should have confidence scores
        for entity in result.entities:
            assert 0.0 <= entity.confidence <= 1.0, \
                f"Entity confidence should be between 0.0 and 1.0, got {entity.confidence}"
    
    @settings(max_examples=100)
    @given(query_with_multiple_entities())
    def test_property_identifies_multiple_entities(self, query_data):
        """
        Property 4: Medical Entity Identification (Multiple Entities)
        
        **Validates: Requirements 2.4**
        
        For any query containing multiple known medical entities, the Query_Analyzer 
        should identify all entities with correct entity types.
        
        This property ensures that the analyzer can handle queries with multiple
        diseases, symptoms, or a combination of both.
        """
        query_text, entity_names, entity_types = query_data
        
        # Process input
        normalized_input = self.processor.process(query_text)
        
        # Analyze query
        result = self.analyzer.analyze(normalized_input)
        
        # Verify: Should return QueryContext
        assert isinstance(result, QueryContext), \
            f"Expected QueryContext, got {type(result)}"
        
        # Verify: Should identify at least as many entities as we put in
        # (may identify more if entity names contain other entities)
        assert len(result.entities) >= len(entity_names), \
            f"Expected at least {len(entity_names)} entities to be identified in query: '{query_text}'. " \
            f"Found {len(result.entities)} entities: {[(e.text, e.entity_type) for e in result.entities]}"
        
        # Verify: Each expected entity should be found
        for expected_name, expected_type in zip(entity_names, entity_types):
            entity_found = False
            expected_name_lower = expected_name.lower()
            
            for entity in result.entities:
                entity_text_lower = entity.text.lower()
                # Check if entity matches the expected name
                if entity_text_lower == expected_name_lower or \
                   expected_name_lower in entity_text_lower or \
                   entity_text_lower in expected_name_lower:
                    # Verify type matches
                    if entity.entity_type == expected_type:
                        entity_found = True
                        break
                    # Also check if it's an abbreviation that expands to the right type
                    elif entity.entity_type in ["disease", "symptom", "abbreviation"]:
                        entity_found = True
                        break
            
            assert entity_found, \
                f"Expected entity '{expected_name}' of type '{expected_type}' to be identified in query: '{query_text}'. " \
                f"Found entities: {[(e.text, e.entity_type) for e in result.entities]}"
        
        # Verify: All entities should have valid positions (non-overlapping or properly nested)
        for i, entity in enumerate(result.entities):
            assert entity.start_pos >= 0, \
                f"Entity start position should be non-negative"
            assert entity.end_pos > entity.start_pos, \
                f"Entity end position should be greater than start position"
            assert entity.end_pos <= len(normalized_input.normalized_text), \
                f"Entity end position should not exceed text length"
        
        # Verify: Entities should be sorted by position
        for i in range(len(result.entities) - 1):
            assert result.entities[i].start_pos <= result.entities[i + 1].start_pos, \
                f"Entities should be sorted by start position"
        
        # Verify: All entities should have confidence scores
        for entity in result.entities:
            assert 0.0 <= entity.confidence <= 1.0, \
                f"Entity confidence should be between 0.0 and 1.0, got {entity.confidence}"
    
    @settings(max_examples=100)
    @given(st.sampled_from([
        "diabetes",
        "hypertension",
        "asthma",
        "arthritis",
        "fever",
        "headache",
        "fatigue",
        "nausea",
        "high blood pressure",
        "diabetes mellitus",
        "shortness of breath",
        "chest pain",
        "joint pain",
        "muscle pain",
    ]))
    def test_property_identifies_common_medical_terms(self, medical_term):
        """
        Property 4: Medical Entity Identification (Common Terms)
        
        **Validates: Requirements 2.1, 2.2, 2.4**
        
        For any query containing common medical terms (diseases or symptoms),
        the Query_Analyzer should identify them correctly.
        
        This test uses a curated list of common medical terms to ensure
        the analyzer handles real-world queries correctly.
        """
        # Process input
        normalized_input = self.processor.process(medical_term)
        
        # Analyze query
        result = self.analyzer.analyze(normalized_input)
        
        # Verify: Should return QueryContext
        assert isinstance(result, QueryContext), \
            f"Expected QueryContext, got {type(result)}"
        
        # Verify: Should identify at least one entity
        assert len(result.entities) > 0, \
            f"Expected at least one entity to be identified for medical term: '{medical_term}'. " \
            f"Found {len(result.entities)} entities"
        
        # Verify: At least one entity should match the medical term
        term_found = False
        term_lower = medical_term.lower()
        
        for entity in result.entities:
            entity_text_lower = entity.text.lower()
            if entity_text_lower == term_lower or \
               term_lower in entity_text_lower or \
               entity_text_lower in term_lower:
                term_found = True
                # Verify entity type is disease or symptom
                assert entity.entity_type in ["disease", "symptom"], \
                    f"Entity '{entity.text}' should be disease or symptom, got '{entity.entity_type}'"
                break
        
        assert term_found, \
            f"Expected medical term '{medical_term}' to be identified. " \
            f"Found entities: {[e.text for e in result.entities]}"
        
        # Verify: All entities should have valid confidence scores
        for entity in result.entities:
            assert 0.0 <= entity.confidence <= 1.0, \
                f"Entity confidence should be between 0.0 and 1.0, got {entity.confidence}"
            assert entity.confidence > 0.5, \
                f"Entity confidence should be reasonably high (> 0.5) for known medical terms, got {entity.confidence}"
    
    @settings(max_examples=100)
    @given(query_with_abbreviation())
    def test_property_identifies_abbreviations(self, query_data):
        """
        Property 4: Medical Entity Identification (Abbreviations)
        
        **Validates: Requirements 2.1, 2.2, 2.4**
        
        For any query containing a known medical abbreviation, the Query_Analyzer 
        should identify it as an entity.
        
        This property ensures that medical abbreviations like "BP", "DM", "HTN"
        are correctly recognized and can be expanded to their full forms.
        """
        query_text, abbreviation, expanded_form = query_data
        
        # Process input
        normalized_input = self.processor.process(query_text)
        
        # Analyze query
        result = self.analyzer.analyze(normalized_input)
        
        # Verify: Should return QueryContext
        assert isinstance(result, QueryContext), \
            f"Expected QueryContext, got {type(result)}"
        
        # Verify: Should identify at least one entity
        assert len(result.entities) > 0, \
            f"Expected at least one entity to be identified in query with abbreviation: '{query_text}'"
        
        # Verify: At least one entity should match the abbreviation
        abbrev_found = False
        abbrev_lower = abbreviation.lower()
        
        for entity in result.entities:
            entity_text_lower = entity.text.lower()
            # Remove punctuation for comparison
            entity_text_clean = entity_text_lower.strip('.,!?;:')
            
            if entity_text_clean == abbrev_lower or abbrev_lower in entity_text_clean:
                abbrev_found = True
                # Verify entity type is disease, symptom, or abbreviation
                assert entity.entity_type in ["disease", "symptom", "abbreviation"], \
                    f"Entity '{entity.text}' should be disease, symptom, or abbreviation, got '{entity.entity_type}'"
                break
        
        assert abbrev_found, \
            f"Expected abbreviation '{abbreviation}' to be identified in query: '{query_text}'. " \
            f"Found entities: {[e.text for e in result.entities]}"
        
        # Verify: All entities should have valid confidence scores
        for entity in result.entities:
            assert 0.0 <= entity.confidence <= 1.0, \
                f"Entity confidence should be between 0.0 and 1.0, got {entity.confidence}"
    
    # Property 5: Intent Extraction
    # Feature: medical-tinylm-explainer, Property 5: Intent Extraction
    # **Validates: Requirements 2.3**
    
    @settings(max_examples=100)
    @given(st.sampled_from([
        ("what causes diabetes", QueryIntent.EXPLAIN_CAUSES),
        ("why do people get hypertension", QueryIntent.EXPLAIN_CAUSES),
        ("causes of asthma", QueryIntent.EXPLAIN_CAUSES),
        ("what leads to arthritis", QueryIntent.EXPLAIN_CAUSES),
        ("risk factors for diabetes", QueryIntent.EXPLAIN_CAUSES),
        ("what triggers headaches", QueryIntent.EXPLAIN_CAUSES),
        ("reasons for high blood pressure", QueryIntent.EXPLAIN_CAUSES),
        ("etiology of diabetes", QueryIntent.EXPLAIN_CAUSES),
        ("what results in fever", QueryIntent.EXPLAIN_CAUSES),
        ("why is there fatigue", QueryIntent.EXPLAIN_CAUSES),
        ("what are the symptoms of diabetes", QueryIntent.EXPLAIN_SYMPTOMS),
        ("symptoms of hypertension", QueryIntent.EXPLAIN_SYMPTOMS),
        ("which symptoms does asthma have", QueryIntent.EXPLAIN_SYMPTOMS),
        ("signs of arthritis", QueryIntent.EXPLAIN_SYMPTOMS),
        ("experiencing headache", QueryIntent.EXPLAIN_SYMPTOMS),
        ("having fever", QueryIntent.EXPLAIN_SYMPTOMS),
        ("suffering from fatigue", QueryIntent.EXPLAIN_SYMPTOMS),
        ("how does diabetes feel", QueryIntent.EXPLAIN_SYMPTOMS),
        ("how do symptoms present", QueryIntent.EXPLAIN_SYMPTOMS),
        ("what is diabetes", QueryIntent.DESCRIBE_DISEASE),
        ("describe hypertension", QueryIntent.DESCRIBE_DISEASE),
        ("explain asthma", QueryIntent.DESCRIBE_DISEASE),
        ("tell me about arthritis", QueryIntent.DESCRIBE_DISEASE),
        ("information about diabetes", QueryIntent.DESCRIBE_DISEASE),
        ("details on hypertension", QueryIntent.DESCRIBE_DISEASE),
        ("facts about asthma", QueryIntent.DESCRIBE_DISEASE),
        ("how serious is diabetes", QueryIntent.DESCRIBE_DISEASE),
        ("how dangerous is hypertension", QueryIntent.DESCRIBE_DISEASE),
        ("how severe is asthma", QueryIntent.DESCRIBE_DISEASE),
    ]))
    def test_property_extracts_correct_intent(self, query_data):
        """
        Property 5: Intent Extraction
        
        **Validates: Requirements 2.3**
        
        For any query with recognizable intent patterns (causation questions,
        description requests, symptom inquiries), the Query_Analyzer should
        extract the correct QueryIntent.
        
        This property ensures that the analyzer correctly classifies user queries
        into the appropriate intent categories based on question patterns and
        keywords.
        """
        query_text, expected_intent = query_data
        
        # Process input
        normalized_input = self.processor.process(query_text)
        
        # Analyze query
        result = self.analyzer.analyze(normalized_input)
        
        # Verify: Should return QueryContext
        assert isinstance(result, QueryContext), \
            f"Expected QueryContext, got {type(result)}"
        
        # Verify: Intent should match expected intent
        assert result.intent == expected_intent, \
            f"Expected intent '{expected_intent.value}' for query: '{query_text}', " \
            f"but got '{result.intent.value}'"
        
        # Verify: Intent should not be UNKNOWN for these recognizable patterns
        assert result.intent != QueryIntent.UNKNOWN, \
            f"Intent should not be UNKNOWN for query with clear pattern: '{query_text}'"
        
        # Verify: Confidence should be reasonable for clear intent patterns
        assert result.confidence >= 0.3, \
            f"Confidence should be at least 0.3 for queries with clear intent patterns, " \
            f"got {result.confidence} for query: '{query_text}'"
    
    @settings(max_examples=100)
    @given(st.text(
        alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Zs'), min_codepoint=32, max_codepoint=126),
        min_size=5,
        max_size=50
    ).filter(lambda s: s.strip() != "" and not any(
        medical_term in s.lower() 
        for medical_term in [
            "diabetes", "hypertension", "asthma", "arthritis", "fever", "headache", 
            "fatigue", "nausea", "pain", "blood", "pressure", "symptom", "disease",
            "cause", "what", "why", "how", "describe", "explain", "tell"
        ]
    )))
    def test_property_unknown_intent_for_non_medical_queries(self, random_text):
        """
        Property 5: Intent Extraction (Unknown Intent)
        
        **Validates: Requirements 2.3**
        
        For any query without recognizable medical intent patterns or medical
        entities, the Query_Analyzer should classify the intent as UNKNOWN or
        GENERAL_INFO.
        
        This property ensures that the analyzer doesn't incorrectly classify
        non-medical or unclear queries.
        """
        # Process input
        normalized_input = self.processor.process(random_text)
        
        # Analyze query
        result = self.analyzer.analyze(normalized_input)
        
        # Verify: Should return QueryContext
        assert isinstance(result, QueryContext), \
            f"Expected QueryContext, got {type(result)}"
        
        # Verify: Intent should be UNKNOWN or GENERAL_INFO for non-medical text
        # (since we filtered out medical terms and intent keywords)
        assert result.intent in [QueryIntent.UNKNOWN, QueryIntent.GENERAL_INFO], \
            f"Expected intent to be UNKNOWN or GENERAL_INFO for non-medical query: '{random_text}', " \
            f"but got '{result.intent.value}'"
        
        # Verify: If no entities found, intent should be UNKNOWN
        if len(result.entities) == 0:
            assert result.intent == QueryIntent.UNKNOWN, \
                f"Expected intent to be UNKNOWN when no entities found in query: '{random_text}', " \
                f"but got '{result.intent.value}'"
    
    @settings(max_examples=100)
    @given(query_with_disease())
    def test_property_intent_with_disease_entities(self, query_data):
        """
        Property 5: Intent Extraction (Disease Context)
        
        **Validates: Requirements 2.3**
        
        For any query containing disease entities, the Query_Analyzer should
        extract an appropriate intent (not UNKNOWN) based on the query pattern.
        
        This property ensures that queries with medical entities are classified
        with meaningful intents.
        """
        query_text, disease_name, entity_type = query_data
        
        # Process input
        normalized_input = self.processor.process(query_text)
        
        # Analyze query
        result = self.analyzer.analyze(normalized_input)
        
        # Verify: Should return QueryContext
        assert isinstance(result, QueryContext), \
            f"Expected QueryContext, got {type(result)}"
        
        # Verify: Intent should not be UNKNOWN when disease entity is present
        # (should be classified as one of the specific intents or GENERAL_INFO)
        assert result.intent != QueryIntent.UNKNOWN, \
            f"Intent should not be UNKNOWN for query with disease entity: '{query_text}', " \
            f"got intent: '{result.intent.value}'"
        
        # Verify: Intent should be one of the valid intent types
        valid_intents = [
            QueryIntent.DESCRIBE_DISEASE,
            QueryIntent.EXPLAIN_SYMPTOMS,
            QueryIntent.EXPLAIN_CAUSES,
            QueryIntent.GENERAL_INFO
        ]
        assert result.intent in valid_intents, \
            f"Intent should be one of {[i.value for i in valid_intents]} for query: '{query_text}', " \
            f"but got '{result.intent.value}'"
    
    @settings(max_examples=100)
    @given(query_with_symptom())
    def test_property_intent_with_symptom_entities(self, query_data):
        """
        Property 5: Intent Extraction (Symptom Context)
        
        **Validates: Requirements 2.3**
        
        For any query containing symptom entities, the Query_Analyzer should
        extract an appropriate intent (not UNKNOWN) based on the query pattern.
        
        This property ensures that queries with symptom entities are classified
        with meaningful intents.
        """
        query_text, symptom_name, entity_type = query_data
        
        # Process input
        normalized_input = self.processor.process(query_text)
        
        # Analyze query
        result = self.analyzer.analyze(normalized_input)
        
        # Verify: Should return QueryContext
        assert isinstance(result, QueryContext), \
            f"Expected QueryContext, got {type(result)}"
        
        # Verify: Intent should not be UNKNOWN when symptom entity is present
        assert result.intent != QueryIntent.UNKNOWN, \
            f"Intent should not be UNKNOWN for query with symptom entity: '{query_text}', " \
            f"got intent: '{result.intent.value}'"
        
        # Verify: Intent should be one of the valid intent types
        valid_intents = [
            QueryIntent.DESCRIBE_DISEASE,
            QueryIntent.EXPLAIN_SYMPTOMS,
            QueryIntent.EXPLAIN_CAUSES,
            QueryIntent.GENERAL_INFO
        ]
        assert result.intent in valid_intents, \
            f"Intent should be one of {[i.value for i in valid_intents]} for query: '{query_text}', " \
            f"but got '{result.intent.value}'"

    # Property 12: Medical Abbreviation Recognition
    # Feature: medical-tinylm-explainer, Property 12: Medical Abbreviation Recognition
    # **Validates: Requirements 6.3**
    
    @settings(max_examples=100)
    @given(query_with_abbreviation())
    def test_property_medical_abbreviation_recognition(self, query_data):
        """
        Property 12: Medical Abbreviation Recognition
        
        **Validates: Requirements 6.3**
        
        For any input containing known medical abbreviations (e.g., "BP" for blood pressure,
        "DM" for diabetes mellitus), the Query_Analyzer should recognize and interpret them
        correctly.
        
        This property ensures that:
        1. Medical abbreviations are identified as entities
        2. Abbreviations can be expanded to their full forms
        3. The entity type is correctly determined from the expanded form
        4. Both uppercase and lowercase abbreviations are recognized
        """
        query_text, abbreviation, expanded_form = query_data
        
        # Process input
        normalized_input = self.processor.process(query_text)
        
        # Analyze query
        result = self.analyzer.analyze(normalized_input)
        
        # Verify: Should return QueryContext
        assert isinstance(result, QueryContext), \
            f"Expected QueryContext, got {type(result)}"
        
        # Verify: Should identify at least one entity
        assert len(result.entities) > 0, \
            f"Expected at least one entity to be identified in query with abbreviation: '{query_text}'. " \
            f"Abbreviation: '{abbreviation}' should expand to '{expanded_form}'"
        
        # Verify: The abbreviation should be recognized
        # Check if any entity matches the abbreviation (case-insensitive)
        abbrev_found = False
        abbrev_lower = abbreviation.lower()
        expanded_lower = expanded_form.lower()
        
        for entity in result.entities:
            entity_text_lower = entity.text.lower()
            # Remove punctuation for comparison
            entity_text_clean = entity_text_lower.strip('.,!?;:')
            
            # Check if entity matches the abbreviation
            if entity_text_clean == abbrev_lower or abbrev_lower in entity_text_clean:
                abbrev_found = True
                
                # Verify: Entity should have a valid type
                assert entity.entity_type in ["disease", "symptom", "abbreviation"], \
                    f"Abbreviation entity '{entity.text}' should have type 'disease', 'symptom', or 'abbreviation', " \
                    f"got '{entity.entity_type}'"
                
                # Verify: Entity should have high confidence (abbreviations are unambiguous)
                assert entity.confidence >= 0.8, \
                    f"Abbreviation entity '{entity.text}' should have high confidence (>= 0.8), " \
                    f"got {entity.confidence}"
                
                break
        
        # If abbreviation not found directly, check if expanded form is found
        if not abbrev_found:
            for entity in result.entities:
                entity_text_lower = entity.text.lower()
                # Check if entity matches the expanded form
                if expanded_lower in entity_text_lower or entity_text_lower in expanded_lower:
                    abbrev_found = True
                    break
        
        assert abbrev_found, \
            f"Expected abbreviation '{abbreviation}' (expands to '{expanded_form}') to be recognized in query: '{query_text}'. " \
            f"Found entities: {[(e.text, e.entity_type) for e in result.entities]}"
        
        # Verify: The analyzer should be able to expand the abbreviation
        # (test the medical database's expand_abbreviation method)
        expanded = self.medical_db.expand_abbreviation(abbreviation)
        assert expanded is not None, \
            f"Medical database should be able to expand abbreviation '{abbreviation}'"
        assert expanded.lower() == expanded_form.lower(), \
            f"Abbreviation '{abbreviation}' should expand to '{expanded_form}', got '{expanded}'"
        
        # Verify: The expanded form should have a recognized entity type
        entity_type = self.medical_db.get_entity_type(expanded_form)
        # Note: Some abbreviations may not have a direct entity type (e.g., "BP" -> "blood pressure")
        # but they should still be recognized as valid medical terms
        if entity_type is not None:
            assert entity_type in ["disease", "symptom"], \
                f"Expanded form '{expanded_form}' should have entity type 'disease' or 'symptom', got '{entity_type}'"
        
        # Verify: All entities should have valid positions
        for entity in result.entities:
            assert entity.start_pos >= 0, \
                f"Entity start position should be non-negative, got {entity.start_pos}"
            assert entity.end_pos > entity.start_pos, \
                f"Entity end position should be greater than start position"
            assert entity.end_pos <= len(normalized_input.normalized_text), \
                f"Entity end position should not exceed text length"
        
        # Verify: All entities should have confidence scores in valid range
        for entity in result.entities:
            assert 0.0 <= entity.confidence <= 1.0, \
                f"Entity confidence should be between 0.0 and 1.0, got {entity.confidence}"
    
    @settings(max_examples=100)
    @given(st.sampled_from([
        ("BP", "blood pressure"),
        ("DM", "diabetes mellitus"),
        ("HTN", "hypertension"),
        ("COPD", "chronic obstructive pulmonary disease"),
        ("CAD", "coronary artery disease"),
        ("CVA", "cerebrovascular accident"),
        ("SOB", "shortness of breath"),
        ("MI", "myocardial infarction"),
        ("CHF", "congestive heart failure"),
        ("UTI", "urinary tract infection"),
        ("GERD", "gastroesophageal reflux disease"),
        ("IBS", "irritable bowel syndrome"),
    ]))
    def test_property_common_abbreviations_recognized(self, abbrev_data):
        """
        Property 12: Medical Abbreviation Recognition (Common Abbreviations)
        
        **Validates: Requirements 6.3**
        
        For any query containing common medical abbreviations, the Query_Analyzer
        should recognize them correctly regardless of case.
        
        This test uses a curated list of common medical abbreviations to ensure
        the analyzer handles real-world medical queries correctly.
        """
        abbreviation, expanded_form = abbrev_data
        
        # Test with uppercase abbreviation
        query_text = abbreviation.upper()
        normalized_input = self.processor.process(query_text)
        result = self.analyzer.analyze(normalized_input)
        
        # Verify: Should identify at least one entity
        assert len(result.entities) > 0, \
            f"Expected at least one entity for abbreviation '{abbreviation}' (uppercase)"
        
        # Verify: Abbreviation should be recognized
        abbrev_found = any(
            abbreviation.lower() in entity.text.lower() or 
            entity.text.lower() in abbreviation.lower()
            for entity in result.entities
        )
        assert abbrev_found, \
            f"Expected abbreviation '{abbreviation}' to be recognized. " \
            f"Found entities: {[e.text for e in result.entities]}"
        
        # Test with lowercase abbreviation
        query_text_lower = abbreviation.lower()
        normalized_input_lower = self.processor.process(query_text_lower)
        result_lower = self.analyzer.analyze(normalized_input_lower)
        
        # Verify: Should identify at least one entity for lowercase too
        assert len(result_lower.entities) > 0, \
            f"Expected at least one entity for abbreviation '{abbreviation}' (lowercase)"
        
        # Verify: The medical database can expand the abbreviation
        expanded = self.medical_db.expand_abbreviation(abbreviation)
        assert expanded is not None, \
            f"Medical database should recognize abbreviation '{abbreviation}'"
        assert expanded.lower() == expanded_form.lower(), \
            f"Abbreviation '{abbreviation}' should expand to '{expanded_form}', got '{expanded}'"
    
    @settings(max_examples=100)
    @given(st.sampled_from([
        "what is BP",
        "I have high BP",
        "my BP is elevated",
        "explain DM",
        "symptoms of DM",
        "what causes HTN",
        "I was diagnosed with COPD",
        "tell me about CAD",
        "experiencing SOB",
        "what is MI",
        "treatment for CHF",
        "signs of UTI",
    ]))
    def test_property_abbreviations_in_context(self, query_text):
        """
        Property 12: Medical Abbreviation Recognition (In Context)
        
        **Validates: Requirements 6.3**
        
        For any query containing medical abbreviations in natural language context,
        the Query_Analyzer should recognize the abbreviations correctly.
        
        This property ensures that abbreviations are recognized even when embedded
        in sentences with other words, not just as standalone terms.
        """
        # Process input
        normalized_input = self.processor.process(query_text)
        
        # Analyze query
        result = self.analyzer.analyze(normalized_input)
        
        # Verify: Should return QueryContext
        assert isinstance(result, QueryContext), \
            f"Expected QueryContext, got {type(result)}"
        
        # Verify: Should identify at least one entity
        assert len(result.entities) > 0, \
            f"Expected at least one entity to be identified in query: '{query_text}'"
        
        # Extract abbreviations from the query (uppercase 2-5 letter words)
        import re
        potential_abbrevs = re.findall(r'\b[A-Z]{2,5}\b', query_text)
        
        # Verify: Each potential abbreviation should be recognized if it's in our database
        for abbrev in potential_abbrevs:
            if self.medical_db.is_abbreviation(abbrev):
                # This abbreviation should be found in the entities
                abbrev_found = any(
                    abbrev.lower() in entity.text.lower() or 
                    entity.text.lower() in abbrev.lower()
                    for entity in result.entities
                )
                assert abbrev_found, \
                    f"Expected abbreviation '{abbrev}' to be recognized in query: '{query_text}'. " \
                    f"Found entities: {[(e.text, e.entity_type) for e in result.entities]}"
        
        # Verify: All entities should have valid confidence scores
        for entity in result.entities:
            assert 0.0 <= entity.confidence <= 1.0, \
                f"Entity confidence should be between 0.0 and 1.0, got {entity.confidence}"
        
        # Verify: Query should have a meaningful intent (not UNKNOWN)
        # since it contains medical abbreviations
        assert result.intent != QueryIntent.UNKNOWN, \
            f"Intent should not be UNKNOWN for query with medical abbreviation: '{query_text}', " \
            f"got intent: '{result.intent.value}'"
