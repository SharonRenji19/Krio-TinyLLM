# Implementation Plan: Medical TinyLM Explainer

## Overview

This implementation plan breaks down the Medical TinyLM Explainer into discrete coding tasks. The system will be built incrementally, starting with core data models and interfaces, then implementing each pipeline component, and finally integrating everything together. Each task builds on previous work to ensure continuous validation.

## Tasks

- [x] 1. Set up project structure and dependencies
  - Create Python project structure with src/ and tests/ directories
  - Set up pyproject.toml or requirements.txt with dependencies: transformers, torch, hypothesis, pytest
  - Create __init__.py files for package structure
  - Set up logging configuration
  - _Requirements: 7.1, 9.5_

- [x] 2. Implement core data models
  - [x] 2.1 Create data model classes
    - Implement NormalizedInput dataclass with original_text, normalized_text, timestamp
    - Implement MedicalEntity dataclass with text, entity_type, confidence, start_pos, end_pos
    - Implement QueryIntent enum with all intent types
    - Implement QueryContext dataclass with normalized_input, entities, intent, confidence
    - Implement GeneratedResponse dataclass with text, query_context, generation_time, model_name, timestamp
    - _Requirements: 2.5, 7.3, 7.4_
  
  - [x] 2.2 Write property test for Query_Context completeness
    - **Property 6: Query Context Completeness**
    - **Validates: Requirements 2.5**
    - Test that Query_Context always contains all required fields

- [x] 3. Implement custom exceptions
  - Create ValidationError exception class for input validation failures
  - Create AnalysisError exception class for query analysis failures
  - Create ModelError exception class for model loading/generation failures
  - Create GenerationError exception class for response generation failures
  - _Requirements: 9.1, 9.2, 9.3, 9.4_

- [x] 4. Implement Input Processor component
  - [x] 4.1 Create InputProcessor class with process() method
    - Implement input validation (check for empty/whitespace-only input)
    - Implement normalization (trim whitespace, preserve medical terms)
    - Return NormalizedInput object with original and normalized text
    - Raise ValidationError for invalid input
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5_
  
  - [x] 4.2 Write property test for input format acceptance
    - **Property 1: Input Format Acceptance**
    - **Validates: Requirements 1.1, 1.2, 1.3**
    - Test that valid inputs (keywords, sentences, paragraphs) are accepted
  
  - [x] 4.3 Write property test for whitespace rejection
    - **Property 2: Whitespace Rejection**
    - **Validates: Requirements 1.4**
    - Test that whitespace-only inputs are rejected
  
  - [x] 4.4 Write property test for medical terminology preservation
    - **Property 3: Medical Terminology Preservation**
    - **Validates: Requirements 1.5**
    - Test that medical terms and special characters are preserved
  
  - [x] 4.5 Write property test for validation error messages
    - **Property 17: Input Validation Error Messages**
    - **Validates: Requirements 9.1**
    - Test that invalid inputs produce descriptive error messages

- [x] 5. Create medical entity database for testing and analysis
  - Create a simple dictionary/JSON file with common medical entities
  - Include diseases: diabetes, hypertension, asthma, arthritis, etc.
  - Include symptoms: fever, headache, fatigue, nausea, etc.
  - Include medical abbreviations: BP→blood pressure, DM→diabetes mellitus, HTN→hypertension
  - _Requirements: 2.1, 2.2, 6.3_

- [x] 6. Implement Query Analyzer component
  - [x] 6.1 Create QueryAnalyzer class with analyze() method
    - Implement pattern matching for intent classification (what, why, how, describe)
    - Implement entity extraction using keyword matching against medical database
    - Extract all medical entities with positions and types
    - Calculate confidence score based on number of entities and intent clarity
    - Return QueryContext object
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5_
  
  - [x] 6.2 Write property test for medical entity identification
    - **Property 4: Medical Entity Identification**
    - **Validates: Requirements 2.1, 2.2, 2.4**
    - Test that queries with known medical entities are identified correctly
  
  - [x] 6.3 Write property test for intent extraction
    - **Property 5: Intent Extraction**
    - **Validates: Requirements 2.3**
    - Test that queries with recognizable patterns extract correct intent
  
  - [x] 6.4 Write property test for medical abbreviation recognition
    - **Property 12: Medical Abbreviation Recognition**
    - **Validates: Requirements 6.3**
    - Test that known medical abbreviations are recognized
  
  - [x] 6.5 Write unit tests for Query Analyzer
    - Test specific example queries with known entities
    - Test ambiguous queries
    - Test queries with no medical content
    - _Requirements: 2.1, 2.2, 2.3, 2.4_

- [x] 7. Checkpoint - Ensure input processing and analysis work correctly
  - Run all tests for InputProcessor and QueryAnalyzer
  - Verify data models are working correctly
  - Ask the user if questions arise

- [x] 8. Implement TinyLM Model Wrapper
  - [x] 8.1 Create TinyLMModel class with __init__() and generate() methods
    - Implement model loading using transformers library (AutoModelForCausalLM, AutoTokenizer)
    - Support model_path parameter for different models (TinyLlama, Phi, etc.)
    - Support device parameter (cpu, cuda, mps)
    - Implement generate() method with configurable parameters (temperature=0.7, top_p=0.9, max_tokens=500)
    - Handle model loading errors and raise ModelError
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5_
  
  - [x] 8.2 Write unit tests for model loading
    - Test successful model initialization
    - Test model loading error handling
    - Test generation with sample prompts
    - _Requirements: 7.1, 7.2_

- [x] 9. Implement Response Generator component
  - [x] 9.1 Create ResponseGenerator class with generate() method
    - Implement prompt construction based on QueryIntent (different templates for each intent)
    - Add system prompt for medical context and safety guidelines
    - Call TinyLMModel.generate() with constructed prompt
    - Implement post-processing: validate non-empty, check length limit, detect incomplete responses
    - Implement safety checks: detect diagnostic claims, harmful content
    - Raise GenerationError for invalid responses
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 4.2, 4.3, 4.4, 5.1, 5.2, 6.2, 6.4, 8.2, 8.4, 8.5_
  
  - [x] 9.2 Write property test for disease description generation
    - **Property 7: Disease Description Generation**
    - **Validates: Requirements 3.1, 3.2, 3.3, 3.4**
    - Test that disease queries produce responses with symptoms, causes, and risk factors
  
  - [x] 9.3 Write property test for symptom explanation content
    - **Property 8: Symptom Explanation Content**
    - **Validates: Requirements 4.2, 4.3**
    - Test that symptom queries produce responses with characteristics and associated conditions
  
  - [x] 9.4 Write property test for no diagnostic claims
    - **Property 9: No Diagnostic Claims**
    - **Validates: Requirements 4.4, 8.5**
    - Test that responses don't contain diagnostic phrases
  
  - [x] 9.5 Write property test for causation explanation
    - **Property 10: Causation Explanation**
    - **Validates: Requirements 5.1, 5.2**
    - Test that causation queries distinguish between causes and risk factors
  
  - [x] 9.6 Write property test for technical term explanation
    - **Property 11: Technical Term Explanation**
    - **Validates: Requirements 6.2**
    - Test that technical terms are followed by explanatory context
  
  - [x] 9.7 Write property test for terminology consistency
    - **Property 13: Terminology Consistency**
    - **Validates: Requirements 6.4**
    - Test that entities are referred to consistently throughout responses
  
  - [x] 9.8 Write property test for uncertainty indication
    - **Property 15: Uncertainty Indication**
    - **Validates: Requirements 8.2**
    - Test that low-confidence queries produce responses with uncertainty markers
  
  - [x] 9.9 Write property test for response length limit
    - **Property 16: Response Length Limit**
    - **Validates: Requirements 8.4**
    - Test that responses don't exceed maximum length
  
  - [x] 9.10 Write property test for incomplete response detection
    - **Property 19: Incomplete Response Detection**
    - **Validates: Requirements 9.4**
    - Test that incomplete responses are detected
  
  - [x] 9.11 Write unit tests for Response Generator
    - Test prompt construction for each intent type
    - Test post-processing and validation
    - Test error handling for model failures
    - _Requirements: 3.1, 4.4, 5.1, 8.5, 9.3, 9.4_

- [x] 10. Checkpoint - Ensure response generation works correctly
  - Run all tests for ResponseGenerator and TinyLMModel
  - Test with actual model if available, or mock model for testing
  - Ask the user if questions arise

- [x] 11. Implement Medical Explainer orchestrator
  - [x] 11.1 Create MedicalExplainer class with explain() method
    - Initialize InputProcessor, QueryAnalyzer, ResponseGenerator, and TinyLMModel in __init__()
    - Implement explain() method that orchestrates the pipeline
    - Handle errors from each component and provide user-friendly messages
    - Implement error logging with timestamp and details
    - Return generated response or error message
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 9.1, 9.2, 9.5, 10.5_
  
  - [x] 11.2 Write property test for pipeline execution flow
    - **Property 14: Pipeline Execution Flow**
    - **Validates: Requirements 7.3, 7.4, 10.5**
    - Test that valid inputs execute through complete pipeline
  
  - [x] 11.3 Write property test for clarification request
    - **Property 18: Clarification Request**
    - **Validates: Requirements 9.2**
    - Test that queries with no medical context produce clarification requests
  
  - [x] 11.4 Write property test for error logging
    - **Property 20: Error Logging**
    - **Validates: Requirements 9.5**
    - Test that errors are logged with timestamp and details
  
  - [x] 11.5 Write integration tests
    - Test end-to-end pipeline with example queries
    - Test error propagation through components
    - Test with various input formats and intents
    - _Requirements: 7.3, 7.4, 9.1, 9.2, 10.5_

- [x] 12. Create command-line interface or API endpoint
  - Create a simple CLI script or Flask/FastAPI endpoint for user interaction
  - Accept user input and call MedicalExplainer.explain()
  - Display generated response or error message
  - _Requirements: 1.1, 1.2, 1.3_

- [x] 13. Final checkpoint - Run all tests and verify system
  - Run complete test suite (unit tests and property tests)
  - Test with actual TinyLM model using example queries
  - Verify all requirements are met
  - Ask the user if questions arise

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Property tests should run minimum 100 iterations each
- Use `hypothesis` library for property-based testing in Python
- Consider using a small model like TinyLlama-1.1B or Phi-2 for testing
- Model fine-tuning (Requirement 7.5) is optional and not included in core tasks
- Medical accuracy validation requires manual review or medical QA datasets
