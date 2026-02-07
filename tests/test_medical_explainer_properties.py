"""
Property-based tests for the MedicalExplainer orchestrator.

These tests verify universal properties that should hold across all valid inputs
using the Hypothesis framework for property-based testing.

Feature: medical-tinylm-explainer
"""

import pytest
from hypothesis import given, strategies as st, settings
from unittest.mock import Mock, patch
from datetime import datetime
from src.medical_explainer import MedicalExplainer
from src.data_models import NormalizedInput, QueryContext, QueryIntent, MedicalEntity
from src.exceptions import ValidationError, AnalysisError, ModelError, GenerationError


# Custom strategies for generating valid medical inputs

@st.composite
def valid_medical_keyword(draw):
    """
    Generate valid medical keyword inputs.
    
    Medical keywords are disease names or symptoms that are in the medical entity database.
    """
    medical_terms = [
        # Diseases from the database
        "diabetes", "hypertension", "asthma", "arthritis", "cancer",
        "pneumonia", "influenza", "migraine", "depression", "anxiety",
        "stroke", "heart disease", "obesity", "osteoporosis", "copd",
        # Symptoms from the database
        "fever", "headache", "fatigue", "nausea", "cough",
        "shortness of breath", "chest pain", "dizziness", "abdominal pain",
        "vomiting", "diarrhea", "constipation", "rash", "joint pain",
        "muscle pain", "swelling", "insomnia", "confusion", "weight loss"
    ]
    return draw(st.sampled_from(medical_terms))


@st.composite
def valid_medical_sentence(draw):
    """
    Generate valid medical sentence inputs (questions or statements).
    
    These are typical user queries about medical conditions using terms from the database.
    """
    templates = [
        "what causes {disease}",
        "what are the symptoms of {disease}",
        "explain {disease}",
        "tell me about {disease}",
        "how do you treat {disease}",
        "what is {disease}",
        "describe {disease}",
        "why do people get {disease}",
        "what are the risk factors for {disease}",
    ]
    
    # Only use diseases that are in the medical entity database
    diseases = [
        "diabetes", "hypertension", "asthma", "arthritis", "cancer",
        "pneumonia", "influenza", "migraine", "depression", "anxiety",
        "stroke", "heart disease", "obesity", "osteoporosis"
    ]
    
    template = draw(st.sampled_from(templates))
    disease = draw(st.sampled_from(diseases))
    
    return template.format(disease=disease)


@st.composite
def valid_medical_paragraph(draw):
    """
    Generate valid medical paragraph inputs (symptom descriptions).
    
    These are longer descriptions of symptoms using terms from the database.
    """
    # Only use symptoms that are in the medical entity database
    symptoms = [
        "fever", "headache", "fatigue", "nausea", "cough",
        "shortness of breath", "dizziness", "chest pain", "abdominal pain",
        "vomiting", "diarrhea", "joint pain", "muscle pain"
    ]
    
    durations = [
        "for the past few days",
        "for the past week",
        "for several days",
        "recently",
        "for a while"
    ]
    
    num_symptoms = draw(st.integers(min_value=1, max_value=3))
    selected_symptoms = [draw(st.sampled_from(symptoms)) for _ in range(num_symptoms)]
    duration = draw(st.sampled_from(durations))
    
    if num_symptoms == 1:
        return f"I have been experiencing {selected_symptoms[0]} {duration}"
    elif num_symptoms == 2:
        return f"I have been experiencing {selected_symptoms[0]} and {selected_symptoms[1]} {duration}"
    else:
        return f"I have been experiencing {selected_symptoms[0]}, {selected_symptoms[1]}, and {selected_symptoms[2]} {duration}"


@st.composite
def valid_medical_input(draw):
    """
    Generate any valid medical input (keyword, sentence, or paragraph).
    
    This combines all valid input types for comprehensive testing.
    """
    input_type = draw(st.sampled_from(['keyword', 'sentence', 'paragraph']))
    
    if input_type == 'keyword':
        return draw(valid_medical_keyword())
    elif input_type == 'sentence':
        return draw(valid_medical_sentence())
    else:
        return draw(valid_medical_paragraph())


class TestMedicalExplainerProperties:
    """Property-based test suite for MedicalExplainer class."""
    
    # Property 14: Pipeline Execution Flow
    # Feature: medical-tinylm-explainer, Property 14: Pipeline Execution Flow
    # **Validates: Requirements 7.3, 7.4, 10.5**
    
    @settings(max_examples=100)
    @given(valid_medical_keyword())
    def test_property_pipeline_executes_for_keyword_inputs(self, keyword_input):
        """
        Property 14: Pipeline Execution Flow (Keywords)
        
        **Validates: Requirements 7.3, 7.4, 10.5**
        
        For any valid keyword input containing medical terms, the Medical_Explainer 
        should execute the complete pipeline (Input_Processor → Query_Analyzer → 
        Response_Generator) and return a generated response.
        
        This property ensures that the orchestrator correctly coordinates all
        components and produces a response for valid medical keywords.
        """
        # Arrange: Mock the TinyLM model using patch context manager
        with patch('src.medical_explainer.TinyLMModel') as mock_model_class:
            mock_model_instance = Mock()
            mock_model_class.return_value = mock_model_instance
            
            # Mock the model's generate method to return a valid response
            mock_model_instance.generate.return_value = (
                "This is a medical explanation about the condition. "
                "It includes information about symptoms, causes, and risk factors."
            )
            
            explainer = MedicalExplainer(model_path="test-model", device="cpu")
            
            # Act: Execute the pipeline
            result = explainer.explain(keyword_input)
            
            # Verify: Should return a non-empty string response
            assert isinstance(result, str), \
                f"Expected string response, got {type(result)}"
            assert result, \
                "Response should not be empty"
            assert len(result) > 0, \
                "Response should have content"
            
            # Verify: Should not be an error message
            # (Valid medical input should produce a response, not an error)
            assert not result.startswith("Error:"), \
                f"Valid medical input should not produce an error. Got: {result}"
            
            # Verify: The model's generate method should have been called
            # (indicating the pipeline executed through to response generation)
            assert mock_model_instance.generate.called, \
                "Pipeline should execute through to model generation"
    
    @settings(max_examples=100)
    @given(valid_medical_sentence())
    def test_property_pipeline_executes_for_sentence_inputs(self, sentence_input):
        """
        Property 14: Pipeline Execution Flow (Sentences)
        
        **Validates: Requirements 7.3, 7.4, 10.5**
        
        For any valid sentence input containing medical queries, the Medical_Explainer 
        should execute the complete pipeline (Input_Processor → Query_Analyzer → 
        Response_Generator) and return a generated response.
        
        This property ensures that the orchestrator correctly handles question-based
        queries and produces appropriate responses.
        """
        # Arrange: Mock the TinyLM model using patch context manager
        with patch('src.medical_explainer.TinyLMModel') as mock_model_class:
            mock_model_instance = Mock()
            mock_model_class.return_value = mock_model_instance
            
            # Mock the model's generate method to return a valid response
            mock_model_instance.generate.return_value = (
                "This is a medical explanation about the condition. "
                "It includes information about symptoms, causes, and risk factors."
            )
            
            explainer = MedicalExplainer(model_path="test-model", device="cpu")
            
            # Act: Execute the pipeline
            result = explainer.explain(sentence_input)
            
            # Verify: Should return a non-empty string response
            assert isinstance(result, str), \
                f"Expected string response, got {type(result)}"
            assert result, \
                "Response should not be empty"
            assert len(result) > 0, \
                "Response should have content"
            
            # Verify: Should not be an error message
            assert not result.startswith("Error:"), \
                f"Valid medical input should not produce an error. Got: {result}"
            
            # Verify: The model's generate method should have been called
            assert mock_model_instance.generate.called, \
                "Pipeline should execute through to model generation"
    
    @settings(max_examples=100)
    @given(valid_medical_paragraph())
    def test_property_pipeline_executes_for_paragraph_inputs(self, paragraph_input):
        """
        Property 14: Pipeline Execution Flow (Paragraphs)
        
        **Validates: Requirements 7.3, 7.4, 10.5**
        
        For any valid paragraph input describing symptoms or conditions, the 
        Medical_Explainer should execute the complete pipeline (Input_Processor → 
        Query_Analyzer → Response_Generator) and return a generated response.
        
        This property ensures that the orchestrator correctly handles longer,
        descriptive inputs and produces appropriate responses.
        """
        # Arrange: Mock the TinyLM model using patch context manager
        with patch('src.medical_explainer.TinyLMModel') as mock_model_class:
            mock_model_instance = Mock()
            mock_model_class.return_value = mock_model_instance
            
            # Mock the model's generate method to return a valid response
            mock_model_instance.generate.return_value = (
                "This is a medical explanation about the symptoms described. "
                "It includes information about potential conditions and recommendations."
            )
            
            explainer = MedicalExplainer(model_path="test-model", device="cpu")
            
            # Act: Execute the pipeline
            result = explainer.explain(paragraph_input)
            
            # Verify: Should return a non-empty string response
            assert isinstance(result, str), \
                f"Expected string response, got {type(result)}"
            assert result, \
                "Response should not be empty"
            assert len(result) > 0, \
                "Response should have content"
            
            # Verify: Should not be an error message
            assert not result.startswith("Error:"), \
                f"Valid medical input should not produce an error. Got: {result}"
            
            # Verify: The model's generate method should have been called
            assert mock_model_instance.generate.called, \
                "Pipeline should execute through to model generation"
    
    @settings(max_examples=100)
    @given(valid_medical_input())
    def test_property_pipeline_executes_for_any_valid_input(self, medical_input):
        """
        Property 14: Pipeline Execution Flow (General)
        
        **Validates: Requirements 7.3, 7.4, 10.5**
        
        For any valid user input containing medical content (keyword, sentence, 
        or paragraph), the Medical_Explainer should execute the complete pipeline 
        (Input_Processor → Query_Analyzer → Response_Generator) and return a 
        generated response.
        
        This is the most general form of the property, ensuring that the pipeline
        works correctly for all types of valid medical inputs. The pipeline should:
        1. Accept and normalize the input (InputProcessor)
        2. Extract medical entities and intent (QueryAnalyzer)
        3. Generate a response using the model (ResponseGenerator)
        4. Return the generated response to the user
        
        The property verifies that:
        - The pipeline completes without errors
        - A non-empty response is returned
        - The response is a string
        - The model's generate method is called (indicating full pipeline execution)
        """
        # Arrange: Mock the TinyLM model using patch context manager
        with patch('src.medical_explainer.TinyLMModel') as mock_model_class:
            mock_model_instance = Mock()
            mock_model_class.return_value = mock_model_instance
            
            # Mock the model's generate method to return a valid response
            mock_model_instance.generate.return_value = (
                "This is a medical explanation. "
                "It provides educational information about the medical topic."
            )
            
            explainer = MedicalExplainer(model_path="test-model", device="cpu")
            
            # Act: Execute the pipeline
            result = explainer.explain(medical_input)
            
            # Verify: Should return a non-empty string response
            assert isinstance(result, str), \
                f"Expected string response, got {type(result)}"
            assert result, \
                "Response should not be empty"
            assert len(result) > 0, \
                "Response should have content"
            
            # Verify: Should not be an error message
            # (Valid medical input should produce a response, not an error)
            assert not result.startswith("Error:"), \
                f"Valid medical input should not produce an error. Input: '{medical_input}', Got: {result}"
            
            # Verify: The model's generate method should have been called
            # This confirms that the pipeline executed all the way through:
            # 1. InputProcessor processed the input
            # 2. QueryAnalyzer analyzed the query
            # 3. ResponseGenerator called the model to generate a response
            assert mock_model_instance.generate.called, \
                "Pipeline should execute through to model generation"
            
            # Verify: The response should be the one returned by the model
            # (confirming the pipeline returned the generated response)
            assert "medical" in result.lower() or "explanation" in result.lower() or "information" in result.lower(), \
                f"Response should contain medical explanation content. Got: {result}"
    
    @settings(max_examples=100)
    @given(valid_medical_input())
    def test_property_pipeline_components_are_called_in_order(self, medical_input):
        """
        Property 14: Pipeline Execution Flow (Component Order)
        
        **Validates: Requirements 7.3, 7.4, 10.5**
        
        For any valid user input, the Medical_Explainer should execute components
        in the correct order: InputProcessor → QueryAnalyzer → ResponseGenerator.
        
        This property verifies that the orchestrator maintains the correct pipeline
        flow and that each component receives the output from the previous component.
        """
        # Arrange: Mock the TinyLM model using patch context manager
        with patch('src.medical_explainer.TinyLMModel') as mock_model_class:
            mock_model_instance = Mock()
            mock_model_class.return_value = mock_model_instance
            
            # Mock the model's generate method
            mock_model_instance.generate.return_value = "Medical explanation response."
            
            explainer = MedicalExplainer(model_path="test-model", device="cpu")
            
            # Mock the components to track calls
            original_process = explainer.input_processor.process
            original_analyze = explainer.query_analyzer.analyze
            original_generate = explainer.response_generator.generate
            
            call_order = []
            
            def mock_process(input_text):
                call_order.append('process')
                return original_process(input_text)
            
            def mock_analyze(normalized_input):
                call_order.append('analyze')
                return original_analyze(normalized_input)
            
            def mock_generate(query_context):
                call_order.append('generate')
                return original_generate(query_context)
            
            explainer.input_processor.process = mock_process
            explainer.query_analyzer.analyze = mock_analyze
            explainer.response_generator.generate = mock_generate
            
            # Act: Execute the pipeline
            result = explainer.explain(medical_input)
            
            # Verify: Components should be called in the correct order
            assert call_order == ['process', 'analyze', 'generate'], \
                f"Pipeline components should be called in order: process → analyze → generate. Got: {call_order}"
            
            # Verify: Should return a valid response
            assert isinstance(result, str), \
                f"Expected string response, got {type(result)}"
            assert result, \
                "Response should not be empty"
    
    @settings(max_examples=100)
    @given(valid_medical_input())
    def test_property_pipeline_passes_data_between_components(self, medical_input):
        """
        Property 14: Pipeline Execution Flow (Data Flow)
        
        **Validates: Requirements 7.3, 7.4, 10.5**
        
        For any valid user input, the Medical_Explainer should correctly pass data
        between components:
        - InputProcessor output (NormalizedInput) → QueryAnalyzer input
        - QueryAnalyzer output (QueryContext) → ResponseGenerator input
        
        This property verifies that the data flow through the pipeline is correct
        and that each component receives the appropriate data structure.
        """
        # Arrange: Mock the TinyLM model using patch context manager
        with patch('src.medical_explainer.TinyLMModel') as mock_model_class:
            mock_model_instance = Mock()
            mock_model_class.return_value = mock_model_instance
            
            # Mock the model's generate method
            mock_model_instance.generate.return_value = "Medical explanation response."
            
            explainer = MedicalExplainer(model_path="test-model", device="cpu")
            
            # Track the data passed between components
            captured_data = {}
            
            original_analyze = explainer.query_analyzer.analyze
            original_generate = explainer.response_generator.generate
            
            def mock_analyze(normalized_input):
                captured_data['normalized_input'] = normalized_input
                return original_analyze(normalized_input)
            
            def mock_generate(query_context):
                captured_data['query_context'] = query_context
                return original_generate(query_context)
            
            explainer.query_analyzer.analyze = mock_analyze
            explainer.response_generator.generate = mock_generate
            
            # Act: Execute the pipeline
            result = explainer.explain(medical_input)
            
            # Verify: NormalizedInput should be passed to QueryAnalyzer
            assert 'normalized_input' in captured_data, \
                "NormalizedInput should be passed to QueryAnalyzer"
            assert isinstance(captured_data['normalized_input'], NormalizedInput), \
                f"Expected NormalizedInput, got {type(captured_data['normalized_input'])}"
            
            # Verify: QueryContext should be passed to ResponseGenerator
            assert 'query_context' in captured_data, \
                "QueryContext should be passed to ResponseGenerator"
            assert isinstance(captured_data['query_context'], QueryContext), \
                f"Expected QueryContext, got {type(captured_data['query_context'])}"
            
            # Verify: The NormalizedInput should contain the original input
            assert captured_data['normalized_input'].original_text == medical_input, \
                "NormalizedInput should contain the original user input"
            
            # Verify: The QueryContext should contain the NormalizedInput
            assert captured_data['query_context'].normalized_input == captured_data['normalized_input'], \
                "QueryContext should contain the NormalizedInput from the previous step"
            
            # Verify: Should return a valid response
            assert isinstance(result, str), \
                f"Expected string response, got {type(result)}"
            assert result, \
                "Response should not be empty"


# Custom strategy for generating non-medical inputs

@st.composite
def non_medical_input(draw):
    """
    Generate inputs with no medical context (no medical entities).
    
    These inputs should not contain any medical terms from the database,
    so the QueryAnalyzer will not identify any entities and will set
    intent to UNKNOWN.
    """
    input_type = draw(st.sampled_from(['fixed_phrase', 'random_words', 'numbers', 'questions']))
    
    if input_type == 'fixed_phrase':
        # Non-medical topics and phrases
        non_medical_phrases = [
            # General questions
            "what is the weather like today",
            "how do I cook pasta",
            "tell me about the solar system",
            "what is the capital of France",
            "how does a car engine work",
            "explain quantum physics",
            "what is machine learning",
            "how to play guitar",
            "what is the meaning of life",
            "tell me a joke",
            # Random words
            "hello world",
            "testing testing",
            "foo bar baz",
            "lorem ipsum dolor",
            "the quick brown fox",
            # Numbers and symbols
            "123 456 789",
            "!@#$%^&*()",
            "abc xyz 123",
            # Vague statements
            "I don't feel well",  # Too vague, no specific medical terms
            "something is wrong",
            "I need help",
            "can you assist me",
            "I have a question",
            # Non-medical topics with question words
            "what causes rain",
            "why is the sky blue",
            "how do airplanes fly",
            "what are the symptoms of a broken computer",  # Not medical
            "explain the causes of traffic jams",
            # Single non-medical words
            "computer",
            "table",
            "chair",
            "book",
            "music",
            "art",
            "science",
            "history",
            "geography",
            "mathematics"
        ]
        return draw(st.sampled_from(non_medical_phrases))
    
    elif input_type == 'random_words':
        # Generate random non-medical words
        non_medical_words = [
            "computer", "table", "chair", "book", "music", "art", "science",
            "history", "geography", "mathematics", "weather", "cooking", "sports",
            "travel", "technology", "business", "education", "entertainment",
            "politics", "economics", "philosophy", "psychology", "sociology",
            "engineering", "architecture", "design", "fashion", "food", "drink"
        ]
        num_words = draw(st.integers(min_value=1, max_value=5))
        words = [draw(st.sampled_from(non_medical_words)) for _ in range(num_words)]
        return ' '.join(words)
    
    elif input_type == 'numbers':
        # Generate numeric or symbolic inputs
        num_digits = draw(st.integers(min_value=3, max_value=10))
        return ''.join([str(draw(st.integers(min_value=0, max_value=9))) for _ in range(num_digits)])
    
    else:  # questions
        # Generate non-medical questions
        question_words = ["what", "why", "how", "when", "where", "who"]
        topics = [
            "the weather", "cooking", "travel", "technology", "sports",
            "music", "art", "history", "science", "mathematics", "computers",
            "cars", "airplanes", "buildings", "books", "movies", "games"
        ]
        question_word = draw(st.sampled_from(question_words))
        topic = draw(st.sampled_from(topics))
        verbs = ["is", "are", "does", "do", "can", "should", "will"]
        verb = draw(st.sampled_from(verbs))
        return f"{question_word} {verb} {topic}"


class TestClarificationRequestProperty:
    """Property-based test suite for clarification request behavior."""
    
    # Property 18: Clarification Request
    # Feature: medical-tinylm-explainer, Property 18: Clarification Request
    # **Validates: Requirements 9.2**
    
    @settings(max_examples=100)
    @given(non_medical_input())
    def test_property_clarification_request_for_no_medical_context(self, non_medical_query):
        """
        Property 18: Clarification Request
        
        **Validates: Requirements 9.2**
        
        For any input where Query_Analyzer cannot identify any medical entities 
        or intent (all entities list is empty and intent is UNKNOWN), the 
        Medical_Explainer should return a message requesting clarification.
        
        This property ensures that when the system cannot extract meaningful
        medical context from the input, it asks the user to provide more
        specific medical information rather than attempting to generate a
        response that might be incorrect or irrelevant.
        
        The clarification message should:
        - Indicate that no medical context was identified
        - Request the user to rephrase with specific medical terms
        - Be clear and helpful
        """
        # Arrange: Mock the TinyLM model using patch context manager
        with patch('src.medical_explainer.TinyLMModel') as mock_model_class:
            mock_model_instance = Mock()
            mock_model_class.return_value = mock_model_instance
            
            # The model's generate method should not be called for non-medical inputs
            # because the system should detect lack of medical context before generation
            mock_model_instance.generate.return_value = "This should not be returned."
            
            explainer = MedicalExplainer(model_path="test-model", device="cpu")
            
            # Act: Execute the pipeline with non-medical input
            result = explainer.explain(non_medical_query)
            
            # Verify: Should return a string response
            assert isinstance(result, str), \
                f"Expected string response, got {type(result)}"
            assert result, \
                "Response should not be empty"
            
            # Verify: Should be an error message (starts with "Error:")
            assert result.startswith("Error:"), \
                f"Non-medical input should produce an error message. Input: '{non_medical_query}', Got: {result}"
            
            # Verify: Should contain clarification request keywords
            result_lower = result.lower()
            clarification_keywords = [
                "clarification",
                "medical terms",
                "rephrase",
                "specific",
                "couldn't identify",
                "medical context"
            ]
            
            # At least one clarification keyword should be present
            has_clarification_keyword = any(
                keyword in result_lower for keyword in clarification_keywords
            )
            assert has_clarification_keyword, \
                f"Clarification message should contain keywords like 'clarification', 'medical terms', or 'rephrase'. Got: {result}"
            
            # Verify: The model's generate method should NOT be called
            # (because we should detect lack of medical context before generation)
            assert not mock_model_instance.generate.called, \
                "Model should not be called when there is no medical context"
    
    @settings(max_examples=100)
    @given(non_medical_input())
    def test_property_clarification_message_is_helpful(self, non_medical_query):
        """
        Property 18: Clarification Request (Message Quality)
        
        **Validates: Requirements 9.2**
        
        For any input with no medical context, the clarification message should
        be helpful and guide the user on how to provide better input.
        
        This property verifies that the clarification message:
        - Explains why the system couldn't process the input
        - Provides guidance on what kind of information is needed
        - Is user-friendly and not overly technical
        """
        # Arrange: Mock the TinyLM model
        with patch('src.medical_explainer.TinyLMModel') as mock_model_class:
            mock_model_instance = Mock()
            mock_model_class.return_value = mock_model_instance
            mock_model_instance.generate.return_value = "This should not be returned."
            
            explainer = MedicalExplainer(model_path="test-model", device="cpu")
            
            # Act: Execute the pipeline
            result = explainer.explain(non_medical_query)
            
            # Verify: Message should explain the problem
            result_lower = result.lower()
            problem_indicators = [
                "couldn't identify",
                "could not identify",
                "no medical",
                "not found",
                "unable to"
            ]
            has_problem_explanation = any(
                indicator in result_lower for indicator in problem_indicators
            )
            assert has_problem_explanation, \
                f"Clarification message should explain why input couldn't be processed. Got: {result}"
            
            # Verify: Message should provide guidance
            guidance_indicators = [
                "please",
                "rephrase",
                "specific",
                "medical terms",
                "disease",
                "symptom",
                "condition"
            ]
            has_guidance = any(
                indicator in result_lower for indicator in guidance_indicators
            )
            assert has_guidance, \
                f"Clarification message should provide guidance on how to improve input. Got: {result}"
            
            # Verify: Message should not be too short (should be informative)
            assert len(result) > 50, \
                f"Clarification message should be informative (>50 chars). Got {len(result)} chars: {result}"
    
    @settings(max_examples=100)
    @given(non_medical_input())
    def test_property_no_generation_for_unclear_queries(self, non_medical_query):
        """
        Property 18: Clarification Request (No Generation)
        
        **Validates: Requirements 9.2**
        
        For any input with no medical context, the system should NOT attempt
        to generate a response using the language model. Instead, it should
        return a clarification request immediately.
        
        This property ensures that the system doesn't waste computational
        resources generating responses for queries it cannot properly handle,
        and prevents potentially incorrect or irrelevant responses.
        """
        # Arrange: Mock the TinyLM model and track if generate is called
        with patch('src.medical_explainer.TinyLMModel') as mock_model_class:
            mock_model_instance = Mock()
            mock_model_class.return_value = mock_model_instance
            
            # Set up a side effect to track if generate is called
            generate_called = []
            def track_generate_call(*args, **kwargs):
                generate_called.append(True)
                return "This should not be returned."
            
            mock_model_instance.generate.side_effect = track_generate_call
            
            explainer = MedicalExplainer(model_path="test-model", device="cpu")
            
            # Act: Execute the pipeline
            result = explainer.explain(non_medical_query)
            
            # Verify: Generate should not have been called
            assert len(generate_called) == 0, \
                f"Model.generate() should not be called for non-medical input. Input: '{non_medical_query}'"
            
            # Verify: Should return a clarification message
            assert result.startswith("Error:"), \
                f"Should return an error message for non-medical input. Got: {result}"
            
            # Verify: The mock's generate method should not be in the call list
            assert not mock_model_instance.generate.called, \
                "Model should not be invoked when there is no medical context to process"


# Custom strategies for generating error-inducing inputs

@st.composite
def validation_error_input(draw):
    """
    Generate inputs that will cause ValidationError.

    These are inputs that fail input validation:
    - Empty strings
    - Whitespace-only strings
    """
    whitespace_chars = [' ', '\t', '\n', '\r', '  ', '   ', '\t\t', '\n\n']
    return draw(st.sampled_from([''] + whitespace_chars))


@st.composite
def any_error_inducing_input(draw):
    """
    Generate inputs that will cause various types of errors.

    This includes:
    - ValidationError: empty/whitespace inputs
    - AnalysisError: non-medical inputs (no entities)
    """
    error_type = draw(st.sampled_from(['validation', 'analysis']))

    if error_type == 'validation':
        return draw(validation_error_input())
    else:
        return draw(non_medical_input())


class TestErrorLoggingProperty:
    """Property-based test suite for error logging behavior."""

    # Property 20: Error Logging
    # Feature: medical-tinylm-explainer, Property 20: Error Logging
    # **Validates: Requirements 9.5**

    @settings(max_examples=100)
    @given(validation_error_input())
    def test_property_validation_errors_are_logged(self, invalid_input):
        """
        Property 20: Error Logging (ValidationError)

        **Validates: Requirements 9.5**

        For any ValidationError that occurs during input processing, the
        Medical_Explainer should log the error with timestamp and error details.

        This property ensures that when input validation fails, the system
        properly logs the error for debugging and monitoring purposes. The
        log should include:
        - Error type (ValidationError)
        - Error message
        - Timestamp
        - User input (sanitized)
        """
        # Arrange: Mock the TinyLM model and capture log messages
        with patch('src.medical_explainer.TinyLMModel') as mock_model_class:
            mock_model_instance = Mock()
            mock_model_class.return_value = mock_model_instance
            mock_model_instance.generate.return_value = "Response"

            # Capture log messages
            with patch('src.medical_explainer.logger') as mock_logger:
                explainer = MedicalExplainer(model_path="test-model", device="cpu")

                # Act: Execute with invalid input (should cause ValidationError)
                result = explainer.explain(invalid_input)

                # Verify: Should return an error message
                assert result.startswith("Error:"), \
                    f"Invalid input should produce an error message. Got: {result}"

                # Verify: Logger.error should have been called
                assert mock_logger.error.called, \
                    "ValidationError should be logged using logger.error()"

                # Verify: Log message should contain error details
                log_calls = mock_logger.error.call_args_list
                assert len(log_calls) > 0, \
                    "At least one error should be logged"

                # Get the log message from the first error call
                log_message = str(log_calls[0])

                # Verify: Log should contain error type
                assert "ValidationError" in log_message or "error" in log_message.lower(), \
                    f"Log should contain error type. Got: {log_message}"

                # Verify: Log should contain timestamp information
                # The log message should contain timestamp-related content
                assert "Timestamp" in log_message or "timestamp" in log_message.lower(), \
                    f"Log should contain timestamp. Got: {log_message}"

    @settings(max_examples=100)
    @given(non_medical_input())
    def test_property_analysis_errors_are_logged(self, non_medical_query):
        """
        Property 20: Error Logging (AnalysisError)

        **Validates: Requirements 9.5**

        For any AnalysisError that occurs during query analysis (when no medical
        context can be identified), the Medical_Explainer should log the error
        with timestamp and error details.

        This property ensures that when the system cannot extract medical context,
        it properly logs this condition for monitoring and debugging.
        """
        # Arrange: Mock the TinyLM model and capture log messages
        with patch('src.medical_explainer.TinyLMModel') as mock_model_class:
            mock_model_instance = Mock()
            mock_model_class.return_value = mock_model_instance
            mock_model_instance.generate.return_value = "Response"

            # Capture log messages
            with patch('src.medical_explainer.logger') as mock_logger:
                explainer = MedicalExplainer(model_path="test-model", device="cpu")

                # Act: Execute with non-medical input (should cause AnalysisError)
                result = explainer.explain(non_medical_query)

                # Verify: Should return an error message
                assert result.startswith("Error:"), \
                    f"Non-medical input should produce an error message. Got: {result}"

                # Verify: Logger.error should have been called
                assert mock_logger.error.called, \
                    "AnalysisError should be logged using logger.error()"

                # Verify: Log message should contain error details
                log_calls = mock_logger.error.call_args_list
                assert len(log_calls) > 0, \
                    "At least one error should be logged"

                # Get the log message
                log_message = str(log_calls[0])

                # Verify: Log should contain error type
                assert "AnalysisError" in log_message or "error" in log_message.lower(), \
                    f"Log should contain error type. Got: {log_message}"

                # Verify: Log should contain timestamp information
                assert "Timestamp" in log_message or "timestamp" in log_message.lower(), \
                    f"Log should contain timestamp. Got: {log_message}"

    @settings(max_examples=100)
    @given(valid_medical_input())
    def test_property_generation_errors_are_logged(self, medical_input):
        """
        Property 20: Error Logging (GenerationError)

        **Validates: Requirements 9.5**

        For any GenerationError that occurs during response generation, the
        Medical_Explainer should log the error with timestamp and error details.

        This property ensures that when response generation fails (e.g., model
        produces invalid output), the error is properly logged.
        """
        # Arrange: Mock the TinyLM model to raise GenerationError
        with patch('src.medical_explainer.TinyLMModel') as mock_model_class:
            mock_model_instance = Mock()
            mock_model_class.return_value = mock_model_instance

            # Make the model raise a GenerationError
            mock_model_instance.generate.side_effect = GenerationError(
                "Generated response failed validation"
            )

            # Capture log messages
            with patch('src.medical_explainer.logger') as mock_logger:
                explainer = MedicalExplainer(model_path="test-model", device="cpu")

                # Act: Execute with valid input (should cause GenerationError)
                result = explainer.explain(medical_input)

                # Verify: Should return an error message
                assert result.startswith("Error:"), \
                    f"GenerationError should produce an error message. Got: {result}"

                # Verify: Logger.error should have been called
                assert mock_logger.error.called, \
                    "GenerationError should be logged using logger.error()"

                # Verify: Log message should contain error details
                log_calls = mock_logger.error.call_args_list
                assert len(log_calls) > 0, \
                    "At least one error should be logged"

                # Get the log message
                log_message = str(log_calls[0])

                # Verify: Log should contain error type
                assert "GenerationError" in log_message or "error" in log_message.lower(), \
                    f"Log should contain error type. Got: {log_message}"

                # Verify: Log should contain timestamp information
                assert "Timestamp" in log_message or "timestamp" in log_message.lower(), \
                    f"Log should contain timestamp. Got: {log_message}"

    @settings(max_examples=100)
    @given(valid_medical_input())
    def test_property_model_errors_are_logged(self, medical_input):
        """
        Property 20: Error Logging (ModelError)

        **Validates: Requirements 9.5**

        For any ModelError that occurs during model inference, the
        Medical_Explainer should log the error with timestamp and error details.

        This property ensures that when the language model fails during
        generation, the error is properly logged for debugging.
        """
        # Arrange: Mock the TinyLM model to raise ModelError
        with patch('src.medical_explainer.TinyLMModel') as mock_model_class:
            mock_model_instance = Mock()
            mock_model_class.return_value = mock_model_instance

            # Make the model raise a ModelError
            mock_model_instance.generate.side_effect = ModelError(
                "Model inference failed"
            )

            # Capture log messages
            with patch('src.medical_explainer.logger') as mock_logger:
                explainer = MedicalExplainer(model_path="test-model", device="cpu")

                # Act: Execute with valid input (should cause ModelError)
                result = explainer.explain(medical_input)

                # Verify: Should return an error message
                assert result.startswith("Error:"), \
                    f"ModelError should produce an error message. Got: {result}"

                # Verify: Logger.error should have been called
                assert mock_logger.error.called, \
                    "ModelError should be logged using logger.error()"

                # Verify: Log message should contain error details
                log_calls = mock_logger.error.call_args_list
                assert len(log_calls) > 0, \
                    "At least one error should be logged"

                # Get the log message
                log_message = str(log_calls[0])

                # Verify: Log should contain error type
                assert "ModelError" in log_message or "error" in log_message.lower(), \
                    f"Log should contain error type. Got: {log_message}"

                # Verify: Log should contain timestamp information
                assert "Timestamp" in log_message or "timestamp" in log_message.lower(), \
                    f"Log should contain timestamp. Got: {log_message}"

    @settings(max_examples=100)
    @given(any_error_inducing_input())
    def test_property_all_errors_include_timestamp(self, error_input):
        """
        Property 20: Error Logging (Timestamp Requirement)

        **Validates: Requirements 9.5**

        For any error that occurs during processing, the logged error should
        include a timestamp indicating when the error occurred.

        This property ensures that all error logs include timing information,
        which is essential for debugging and monitoring system behavior.
        """
        # Arrange: Mock the TinyLM model and capture log messages
        with patch('src.medical_explainer.TinyLMModel') as mock_model_class:
            mock_model_instance = Mock()
            mock_model_class.return_value = mock_model_instance
            mock_model_instance.generate.return_value = "Response"

            # Capture log messages
            with patch('src.medical_explainer.logger') as mock_logger:
                explainer = MedicalExplainer(model_path="test-model", device="cpu")

                # Act: Execute with error-inducing input
                result = explainer.explain(error_input)

                # Verify: Should return an error message
                assert result.startswith("Error:"), \
                    f"Error-inducing input should produce an error message. Got: {result}"

                # Verify: Logger.error should have been called
                assert mock_logger.error.called, \
                    "Errors should be logged using logger.error()"

                # Verify: Log message should contain timestamp
                log_calls = mock_logger.error.call_args_list
                assert len(log_calls) > 0, \
                    "At least one error should be logged"

                # Get the log message
                log_message = str(log_calls[0])

                # Verify: Log should contain timestamp information
                # The _log_error method includes timestamp in ISO format
                assert "Timestamp" in log_message or "timestamp" in log_message.lower(), \
                    f"Log should contain timestamp. Got: {log_message}"

    @settings(max_examples=100)
    @given(any_error_inducing_input())
    def test_property_all_errors_include_error_details(self, error_input):
        """
        Property 20: Error Logging (Error Details Requirement)

        **Validates: Requirements 9.5**

        For any error that occurs during processing, the logged error should
        include detailed information about the error (error type and message).

        This property ensures that all error logs include sufficient information
        for debugging, including what type of error occurred and why.
        """
        # Arrange: Mock the TinyLM model and capture log messages
        with patch('src.medical_explainer.TinyLMModel') as mock_model_class:
            mock_model_instance = Mock()
            mock_model_class.return_value = mock_model_instance
            mock_model_instance.generate.return_value = "Response"

            # Capture log messages
            with patch('src.medical_explainer.logger') as mock_logger:
                explainer = MedicalExplainer(model_path="test-model", device="cpu")

                # Act: Execute with error-inducing input
                result = explainer.explain(error_input)

                # Verify: Should return an error message
                assert result.startswith("Error:"), \
                    f"Error-inducing input should produce an error message. Got: {result}"

                # Verify: Logger.error should have been called
                assert mock_logger.error.called, \
                    "Errors should be logged using logger.error()"

                # Verify: Log message should contain error details
                log_calls = mock_logger.error.call_args_list
                assert len(log_calls) > 0, \
                    "At least one error should be logged"

                # Get the log message
                log_message = str(log_calls[0])

                # Verify: Log should contain error type information
                # The _log_error method includes error_type parameter
                assert "Error" in log_message or "error" in log_message.lower(), \
                    f"Log should contain error type/details. Got: {log_message}"

                # Verify: Log should contain some descriptive message
                # The log should be more than just a few characters
                assert len(log_message) > 20, \
                    f"Log should contain detailed error information. Got: {log_message}"

    @settings(max_examples=100)
    @given(any_error_inducing_input())
    def test_property_errors_include_sanitized_input(self, error_input):
        """
        Property 20: Error Logging (Input Context)

        **Validates: Requirements 9.5**

        For any error that occurs during processing, the logged error should
        include the user input (sanitized) to provide context for debugging.

        This property ensures that error logs include information about what
        input caused the error, which is essential for reproducing and fixing
        issues. The input should be sanitized (truncated if too long) to
        prevent log pollution.
        """
        # Arrange: Mock the TinyLM model and capture log messages
        with patch('src.medical_explainer.TinyLMModel') as mock_model_class:
            mock_model_instance = Mock()
            mock_model_class.return_value = mock_model_instance
            mock_model_instance.generate.return_value = "Response"

            # Capture log messages
            with patch('src.medical_explainer.logger') as mock_logger:
                explainer = MedicalExplainer(model_path="test-model", device="cpu")

                # Act: Execute with error-inducing input
                result = explainer.explain(error_input)

                # Verify: Should return an error message
                assert result.startswith("Error:"), \
                    f"Error-inducing input should produce an error message. Got: {result}"

                # Verify: Logger.error should have been called
                assert mock_logger.error.called, \
                    "Errors should be logged using logger.error()"

                # Verify: Log message should contain input context
                log_calls = mock_logger.error.call_args_list
                assert len(log_calls) > 0, \
                    "At least one error should be logged"

                # Get the log message
                log_message = str(log_calls[0])

                # Verify: Log should contain "Input:" or similar indicator
                assert "Input" in log_message or "input" in log_message.lower(), \
                    f"Log should contain input context. Got: {log_message}"



# Custom strategies for generating error-inducing inputs

@st.composite
def validation_error_input(draw):
    """
    Generate inputs that will cause ValidationError.
    
    These are inputs that fail input validation:
    - Empty strings
    - Whitespace-only strings (various combinations)
    """
    # Generate various whitespace combinations to ensure 100+ unique examples
    whitespace_type = draw(st.sampled_from(['space', 'tab', 'newline', 'mixed', 'empty']))
    
    if whitespace_type == 'empty':
        return ''
    elif whitespace_type == 'space':
        # Generate 1-10 spaces
        num_spaces = draw(st.integers(min_value=1, max_value=10))
        return ' ' * num_spaces
    elif whitespace_type == 'tab':
        # Generate 1-5 tabs
        num_tabs = draw(st.integers(min_value=1, max_value=5))
        return '\t' * num_tabs
    elif whitespace_type == 'newline':
        # Generate 1-5 newlines
        num_newlines = draw(st.integers(min_value=1, max_value=5))
        return '\n' * num_newlines
    else:  # mixed
        # Generate mixed whitespace
        num_chars = draw(st.integers(min_value=1, max_value=10))
        chars = [draw(st.sampled_from([' ', '\t', '\n', '\r'])) for _ in range(num_chars)]
        return ''.join(chars)


@st.composite
def any_error_inducing_input(draw):
    """
    Generate inputs that will cause various types of errors.
    
    This includes:
    - ValidationError: empty/whitespace inputs
    - AnalysisError: non-medical inputs (no entities)
    """
    error_type = draw(st.sampled_from(['validation', 'analysis']))
    
    if error_type == 'validation':
        return draw(validation_error_input())
    else:
        return draw(non_medical_input())


class TestErrorLoggingProperty:
    """Property-based test suite for error logging behavior."""
    
    # Property 20: Error Logging
    # Feature: medical-tinylm-explainer, Property 20: Error Logging
    # **Validates: Requirements 9.5**
    
    @settings(max_examples=100)
    @given(validation_error_input())
    def test_property_validation_errors_are_logged(self, invalid_input):
        """
        Property 20: Error Logging (ValidationError)
        
        **Validates: Requirements 9.5**
        
        For any ValidationError that occurs during input processing, the 
        Medical_Explainer should log the error with timestamp and error details.
        
        This property ensures that when input validation fails, the system
        properly logs the error for debugging and monitoring purposes. The
        log should include:
        - Error type (ValidationError)
        - Error message
        - Timestamp
        - User input (sanitized)
        """
        # Arrange: Mock the TinyLM model and capture log messages
        with patch('src.medical_explainer.TinyLMModel') as mock_model_class:
            mock_model_instance = Mock()
            mock_model_class.return_value = mock_model_instance
            mock_model_instance.generate.return_value = "Response"
            
            # Capture log messages
            with patch('src.medical_explainer.logger') as mock_logger:
                explainer = MedicalExplainer(model_path="test-model", device="cpu")
                
                # Act: Execute with invalid input (should cause ValidationError)
                result = explainer.explain(invalid_input)
                
                # Verify: Should return an error message
                assert result.startswith("Error:"), \
                    f"Invalid input should produce an error message. Got: {result}"
                
                # Verify: Logger.error should have been called
                assert mock_logger.error.called, \
                    "ValidationError should be logged using logger.error()"
                
                # Verify: Log message should contain error details
                log_calls = mock_logger.error.call_args_list
                assert len(log_calls) > 0, \
                    "At least one error should be logged"
                
                # Get the log message from the first error call
                log_message = str(log_calls[0])
                
                # Verify: Log should contain error type
                assert "ValidationError" in log_message or "error" in log_message.lower(), \
                    f"Log should contain error type. Got: {log_message}"
                
                # Verify: Log should contain timestamp information
                # The log message should contain timestamp-related content
                assert "Timestamp" in log_message or "timestamp" in log_message.lower(), \
                    f"Log should contain timestamp. Got: {log_message}"
    
    @settings(max_examples=100)
    @given(non_medical_input())
    def test_property_analysis_errors_are_logged(self, non_medical_query):
        """
        Property 20: Error Logging (AnalysisError)
        
        **Validates: Requirements 9.5**
        
        For any AnalysisError that occurs during query analysis (when no medical
        context can be identified), the Medical_Explainer should log the error 
        with timestamp and error details.
        
        This property ensures that when the system cannot extract medical context,
        it properly logs this condition for monitoring and debugging.
        """
        # Arrange: Mock the TinyLM model and capture log messages
        with patch('src.medical_explainer.TinyLMModel') as mock_model_class:
            mock_model_instance = Mock()
            mock_model_class.return_value = mock_model_instance
            mock_model_instance.generate.return_value = "Response"
            
            # Capture log messages
            with patch('src.medical_explainer.logger') as mock_logger:
                explainer = MedicalExplainer(model_path="test-model", device="cpu")
                
                # Act: Execute with non-medical input (should cause AnalysisError)
                result = explainer.explain(non_medical_query)
                
                # Verify: Should return an error message
                assert result.startswith("Error:"), \
                    f"Non-medical input should produce an error message. Got: {result}"
                
                # Verify: Logger.error should have been called
                assert mock_logger.error.called, \
                    "AnalysisError should be logged using logger.error()"
                
                # Verify: Log message should contain error details
                log_calls = mock_logger.error.call_args_list
                assert len(log_calls) > 0, \
                    "At least one error should be logged"
                
                # Get the log message
                log_message = str(log_calls[0])
                
                # Verify: Log should contain error type
                assert "AnalysisError" in log_message or "error" in log_message.lower(), \
                    f"Log should contain error type. Got: {log_message}"
                
                # Verify: Log should contain timestamp information
                assert "Timestamp" in log_message or "timestamp" in log_message.lower(), \
                    f"Log should contain timestamp. Got: {log_message}"
    
    @settings(max_examples=100)
    @given(valid_medical_input())
    def test_property_generation_errors_are_logged(self, medical_input):
        """
        Property 20: Error Logging (GenerationError)
        
        **Validates: Requirements 9.5**
        
        For any GenerationError that occurs during response generation, the 
        Medical_Explainer should log the error with timestamp and error details.
        
        This property ensures that when response generation fails (e.g., model
        produces invalid output), the error is properly logged.
        """
        # Arrange: Mock the TinyLM model to raise GenerationError
        with patch('src.medical_explainer.TinyLMModel') as mock_model_class:
            mock_model_instance = Mock()
            mock_model_class.return_value = mock_model_instance
            
            # Make the model raise a GenerationError
            mock_model_instance.generate.side_effect = GenerationError(
                "Generated response failed validation"
            )
            
            # Capture log messages
            with patch('src.medical_explainer.logger') as mock_logger:
                explainer = MedicalExplainer(model_path="test-model", device="cpu")
                
                # Act: Execute with valid input (should cause GenerationError)
                result = explainer.explain(medical_input)
                
                # Verify: Should return an error message
                assert result.startswith("Error:"), \
                    f"GenerationError should produce an error message. Got: {result}"
                
                # Verify: Logger.error should have been called
                assert mock_logger.error.called, \
                    "GenerationError should be logged using logger.error()"
                
                # Verify: Log message should contain error details
                log_calls = mock_logger.error.call_args_list
                assert len(log_calls) > 0, \
                    "At least one error should be logged"
                
                # Get the log message
                log_message = str(log_calls[0])
                
                # Verify: Log should contain error type
                assert "GenerationError" in log_message or "error" in log_message.lower(), \
                    f"Log should contain error type. Got: {log_message}"
                
                # Verify: Log should contain timestamp information
                assert "Timestamp" in log_message or "timestamp" in log_message.lower(), \
                    f"Log should contain timestamp. Got: {log_message}"
    
    @settings(max_examples=100)
    @given(valid_medical_input())
    def test_property_model_errors_are_logged(self, medical_input):
        """
        Property 20: Error Logging (ModelError)
        
        **Validates: Requirements 9.5**
        
        For any ModelError that occurs during model inference, the 
        Medical_Explainer should log the error with timestamp and error details.
        
        This property ensures that when the language model fails during
        generation, the error is properly logged for debugging.
        """
        # Arrange: Mock the TinyLM model to raise ModelError
        with patch('src.medical_explainer.TinyLMModel') as mock_model_class:
            mock_model_instance = Mock()
            mock_model_class.return_value = mock_model_instance
            
            # Make the model raise a ModelError
            mock_model_instance.generate.side_effect = ModelError(
                "Model inference failed"
            )
            
            # Capture log messages
            with patch('src.medical_explainer.logger') as mock_logger:
                explainer = MedicalExplainer(model_path="test-model", device="cpu")
                
                # Act: Execute with valid input (should cause ModelError)
                result = explainer.explain(medical_input)
                
                # Verify: Should return an error message
                assert result.startswith("Error:"), \
                    f"ModelError should produce an error message. Got: {result}"
                
                # Verify: Logger.error should have been called
                assert mock_logger.error.called, \
                    "ModelError should be logged using logger.error()"
                
                # Verify: Log message should contain error details
                log_calls = mock_logger.error.call_args_list
                assert len(log_calls) > 0, \
                    "At least one error should be logged"
                
                # Get the log message
                log_message = str(log_calls[0])
                
                # Verify: Log should contain error type
                assert "ModelError" in log_message or "error" in log_message.lower(), \
                    f"Log should contain error type. Got: {log_message}"
                
                # Verify: Log should contain timestamp information
                assert "Timestamp" in log_message or "timestamp" in log_message.lower(), \
                    f"Log should contain timestamp. Got: {log_message}"
    
    @settings(max_examples=100)
    @given(any_error_inducing_input())
    def test_property_all_errors_include_timestamp(self, error_input):
        """
        Property 20: Error Logging (Timestamp Requirement)
        
        **Validates: Requirements 9.5**
        
        For any error that occurs during processing, the logged error should
        include a timestamp indicating when the error occurred.
        
        This property ensures that all error logs include timing information,
        which is essential for debugging and monitoring system behavior.
        """
        # Arrange: Mock the TinyLM model and capture log messages
        with patch('src.medical_explainer.TinyLMModel') as mock_model_class:
            mock_model_instance = Mock()
            mock_model_class.return_value = mock_model_instance
            mock_model_instance.generate.return_value = "Response"
            
            # Capture log messages
            with patch('src.medical_explainer.logger') as mock_logger:
                explainer = MedicalExplainer(model_path="test-model", device="cpu")
                
                # Act: Execute with error-inducing input
                result = explainer.explain(error_input)
                
                # Verify: Should return an error message
                assert result.startswith("Error:"), \
                    f"Error-inducing input should produce an error message. Got: {result}"
                
                # Verify: Logger.error should have been called
                assert mock_logger.error.called, \
                    "Errors should be logged using logger.error()"
                
                # Verify: Log message should contain timestamp
                log_calls = mock_logger.error.call_args_list
                assert len(log_calls) > 0, \
                    "At least one error should be logged"
                
                # Get the log message
                log_message = str(log_calls[0])
                
                # Verify: Log should contain timestamp information
                # The _log_error method includes timestamp in ISO format
                assert "Timestamp" in log_message or "timestamp" in log_message.lower(), \
                    f"Log should contain timestamp. Got: {log_message}"
    
    @settings(max_examples=100)
    @given(any_error_inducing_input())
    def test_property_all_errors_include_error_details(self, error_input):
        """
        Property 20: Error Logging (Error Details Requirement)
        
        **Validates: Requirements 9.5**
        
        For any error that occurs during processing, the logged error should
        include detailed information about the error (error type and message).
        
        This property ensures that all error logs include sufficient information
        for debugging, including what type of error occurred and why.
        """
        # Arrange: Mock the TinyLM model and capture log messages
        with patch('src.medical_explainer.TinyLMModel') as mock_model_class:
            mock_model_instance = Mock()
            mock_model_class.return_value = mock_model_instance
            mock_model_instance.generate.return_value = "Response"
            
            # Capture log messages
            with patch('src.medical_explainer.logger') as mock_logger:
                explainer = MedicalExplainer(model_path="test-model", device="cpu")
                
                # Act: Execute with error-inducing input
                result = explainer.explain(error_input)
                
                # Verify: Should return an error message
                assert result.startswith("Error:"), \
                    f"Error-inducing input should produce an error message. Got: {result}"
                
                # Verify: Logger.error should have been called
                assert mock_logger.error.called, \
                    "Errors should be logged using logger.error()"
                
                # Verify: Log message should contain error details
                log_calls = mock_logger.error.call_args_list
                assert len(log_calls) > 0, \
                    "At least one error should be logged"
                
                # Get the log message
                log_message = str(log_calls[0])
                
                # Verify: Log should contain error type information
                # The _log_error method includes error_type parameter
                assert "Error" in log_message or "error" in log_message.lower(), \
                    f"Log should contain error type/details. Got: {log_message}"
                
                # Verify: Log should contain some descriptive message
                # The log should be more than just a few characters
                assert len(log_message) > 20, \
                    f"Log should contain detailed error information. Got: {log_message}"
    
    @settings(max_examples=100)
    @given(any_error_inducing_input())
    def test_property_errors_include_sanitized_input(self, error_input):
        """
        Property 20: Error Logging (Input Context)
        
        **Validates: Requirements 9.5**
        
        For any error that occurs during processing, the logged error should
        include the user input (sanitized) to provide context for debugging.
        
        This property ensures that error logs include information about what
        input caused the error, which is essential for reproducing and fixing
        issues. The input should be sanitized (truncated if too long) to
        prevent log pollution.
        """
        # Arrange: Mock the TinyLM model and capture log messages
        with patch('src.medical_explainer.TinyLMModel') as mock_model_class:
            mock_model_instance = Mock()
            mock_model_class.return_value = mock_model_instance
            mock_model_instance.generate.return_value = "Response"
            
            # Capture log messages
            with patch('src.medical_explainer.logger') as mock_logger:
                explainer = MedicalExplainer(model_path="test-model", device="cpu")
                
                # Act: Execute with error-inducing input
                result = explainer.explain(error_input)
                
                # Verify: Should return an error message
                assert result.startswith("Error:"), \
                    f"Error-inducing input should produce an error message. Got: {result}"
                
                # Verify: Logger.error should have been called
                assert mock_logger.error.called, \
                    "Errors should be logged using logger.error()"
                
                # Verify: Log message should contain input context
                log_calls = mock_logger.error.call_args_list
                assert len(log_calls) > 0, \
                    "At least one error should be logged"
                
                # Get the log message
                log_message = str(log_calls[0])
                
                # Verify: Log should contain "Input:" or similar indicator
                assert "Input" in log_message or "input" in log_message.lower(), \
                    f"Log should contain input context. Got: {log_message}"
