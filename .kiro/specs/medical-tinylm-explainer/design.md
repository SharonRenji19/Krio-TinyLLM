# Design Document: Medical TinyLM Explainer

## Overview

The Medical TinyLM Explainer is a medical information system that processes natural language queries about diseases, symptoms, and medical conditions, then generates educational explanations using a small language model. The system follows a pipeline architecture with three main stages: input processing, query analysis, and response generation.

The design emphasizes modularity, allowing each component to be developed and tested independently. The system uses a pre-trained TinyLM model (such as TinyLlama, Phi, or similar small language models) as the core generation engine, with optional fine-tuning for medical domain adaptation.

## Architecture

### High-Level Architecture

```mermaid
graph LR
    A[User Input] --> B[Input Processor]
    B --> C[Query Analyzer]
    C --> D[Response Generator]
    D --> E[TinyLM Model]
    E --> D
    D --> F[Generated Response]
```

### Component Overview

1. **Input Processor**: Validates and normalizes user input, handling various formats (keywords, sentences, paragraphs)
2. **Query Analyzer**: Extracts medical entities and intent from normalized input using pattern matching and NLP techniques
3. **Response Generator**: Constructs prompts for the TinyLM and post-processes generated responses
4. **TinyLM Model**: Pre-trained small language model that generates medical explanations
5. **Medical Explainer**: Orchestrator that coordinates the pipeline flow

### Data Flow

1. User provides input in any format (keyword, sentence, or paragraph)
2. Input Processor validates and normalizes the input
3. Query Analyzer extracts medical entities (diseases, symptoms) and intent (describe, explain causes, etc.)
4. Response Generator creates a structured prompt based on the query context
5. TinyLM Model generates a response based on the prompt
6. Response Generator post-processes and validates the output
7. Final response is returned to the user

## Components and Interfaces

### Input Processor

**Responsibility**: Validate and normalize user input

**Interface**:
```python
class InputProcessor:
    def process(self, raw_input: str) -> NormalizedInput:
        """
        Validates and normalizes user input.
        
        Args:
            raw_input: Raw string input from user
            
        Returns:
            NormalizedInput object containing cleaned text
            
        Raises:
            ValidationError: If input is empty or invalid
        """
```

**Implementation Details**:
- Trim leading/trailing whitespace
- Validate input is not empty or whitespace-only
- Preserve medical terminology and special characters
- Convert to lowercase for entity matching (preserve original for display)
- Remove excessive whitespace while preserving sentence structure

### Query Analyzer

**Responsibility**: Extract medical entities and intent from normalized input

**Interface**:
```python
class QueryAnalyzer:
    def analyze(self, normalized_input: NormalizedInput) -> QueryContext:
        """
        Extracts medical entities and intent from input.
        
        Args:
            normalized_input: Normalized input from Input Processor
            
        Returns:
            QueryContext containing entities and intent
        """
```

**Implementation Details**:
- Use pattern matching to identify question types (what, why, how, describe)
- Extract medical entities using:
  - Keyword matching against medical terminology database
  - Named entity recognition (if available in TinyLM)
  - Pattern-based extraction for common medical terms
- Classify intent into categories:
  - DESCRIBE_DISEASE: User wants disease description
  - EXPLAIN_SYMPTOMS: User wants symptom information
  - EXPLAIN_CAUSES: User wants causation information
  - GENERAL_INFO: User wants general medical information
- Handle multiple entities in a single query

### Response Generator

**Responsibility**: Generate prompts for TinyLM and post-process responses

**Interface**:
```python
class ResponseGenerator:
    def generate(self, query_context: QueryContext) -> str:
        """
        Generates medical explanation based on query context.
        
        Args:
            query_context: Analyzed query with entities and intent
            
        Returns:
            Generated medical explanation
            
        Raises:
            GenerationError: If model fails or produces invalid output
        """
```

**Implementation Details**:
- Construct structured prompts based on intent:
  - For DESCRIBE_DISEASE: "Explain the disease [entity] including its symptoms, causes, and characteristics."
  - For EXPLAIN_SYMPTOMS: "Describe the symptom [entity], its characteristics, and potential associated conditions."
  - For EXPLAIN_CAUSES: "Explain the causes and risk factors for [entity]."
- Include system prompt for medical context and safety:
  - "You are a medical education assistant. Provide factual, educational information. Do not provide medical advice or diagnoses."
- Post-process generated text:
  - Validate response is not empty
  - Check for harmful content or diagnostic claims
  - Ensure response is coherent and complete
  - Limit response length (e.g., 500 tokens max)

### TinyLM Model Wrapper

**Responsibility**: Interface with the pre-trained language model

**Interface**:
```python
class TinyLMModel:
    def __init__(self, model_path: str, device: str = "cpu"):
        """
        Initializes the TinyLM model.
        
        Args:
            model_path: Path to pre-trained model weights
            device: Device to run model on (cpu, cuda, mps)
        """
    
    def generate(self, prompt: str, max_tokens: int = 500) -> str:
        """
        Generates text based on prompt.
        
        Args:
            prompt: Input prompt for generation
            max_tokens: Maximum tokens to generate
            
        Returns:
            Generated text
            
        Raises:
            ModelError: If generation fails
        """
```

**Implementation Details**:
- Load model using transformers library (HuggingFace)
- Support common small models: TinyLlama-1.1B, Phi-2, Qwen-1.8B
- Configure generation parameters:
  - Temperature: 0.7 (balanced creativity and consistency)
  - Top-p: 0.9 (nucleus sampling)
  - Max tokens: 500
  - Stop sequences: ["\n\n\n", "User:", "Question:"]
- Handle model loading errors gracefully
- Support optional fine-tuned weights

### Medical Explainer (Orchestrator)

**Responsibility**: Coordinate the pipeline and handle errors

**Interface**:
```python
class MedicalExplainer:
    def explain(self, user_input: str) -> str:
        """
        Main entry point for medical explanations.
        
        Args:
            user_input: Raw user input
            
        Returns:
            Medical explanation
            
        Raises:
            ExplainerError: If any component fails
        """
```

**Implementation Details**:
- Initialize all components during construction
- Orchestrate pipeline: Input → Process → Analyze → Generate
- Handle errors from each component and provide user-friendly messages
- Log all requests and errors for monitoring
- Implement retry logic for transient model failures

## Data Models

### NormalizedInput

```python
@dataclass
class NormalizedInput:
    original_text: str      # Original user input
    normalized_text: str    # Cleaned and normalized text
    timestamp: datetime     # When input was processed
```

### MedicalEntity

```python
@dataclass
class MedicalEntity:
    text: str              # Entity text as it appears in input
    entity_type: str       # Type: disease, symptom, cause, risk_factor
    confidence: float      # Confidence score (0.0 to 1.0)
    start_pos: int        # Start position in normalized text
    end_pos: int          # End position in normalized text
```

### QueryIntent

```python
class QueryIntent(Enum):
    DESCRIBE_DISEASE = "describe_disease"
    EXPLAIN_SYMPTOMS = "explain_symptoms"
    EXPLAIN_CAUSES = "explain_causes"
    GENERAL_INFO = "general_info"
    UNKNOWN = "unknown"
```

### QueryContext

```python
@dataclass
class QueryContext:
    normalized_input: NormalizedInput
    entities: List[MedicalEntity]
    intent: QueryIntent
    confidence: float      # Overall confidence in analysis
```

### GeneratedResponse

```python
@dataclass
class GeneratedResponse:
    text: str             # Generated explanation
    query_context: QueryContext
    generation_time: float  # Time taken to generate (seconds)
    model_name: str       # Name of model used
    timestamp: datetime
```

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*


### Property 1: Input Format Acceptance
*For any* valid input string (keyword, sentence, or paragraph format), the Input_Processor should successfully accept and normalize it, producing a NormalizedInput object.

**Validates: Requirements 1.1, 1.2, 1.3**

### Property 2: Whitespace Rejection
*For any* string composed entirely of whitespace characters or empty string, the Input_Processor should reject it and raise a ValidationError.

**Validates: Requirements 1.4**

### Property 3: Medical Terminology Preservation
*For any* input containing medical terminology and special characters, normalization should preserve these elements in the normalized text.

**Validates: Requirements 1.5**

### Property 4: Medical Entity Identification
*For any* query containing known medical entities (diseases, symptoms), the Query_Analyzer should identify all entities with correct entity types.

**Validates: Requirements 2.1, 2.2, 2.4**

### Property 5: Intent Extraction
*For any* query with recognizable intent patterns (causation questions, description requests), the Query_Analyzer should extract the correct QueryIntent.

**Validates: Requirements 2.3**

### Property 6: Query Context Completeness
*For any* normalized input processed by Query_Analyzer, the resulting Query_Context should contain all required fields (normalized_input, entities, intent, confidence).

**Validates: Requirements 2.5**

### Property 7: Disease Description Generation
*For any* Query_Context with DESCRIBE_DISEASE intent, the Response_Generator should produce a non-empty response containing information about symptoms, causes, and risk factors.

**Validates: Requirements 3.1, 3.2, 3.3, 3.4**

### Property 8: Symptom Explanation Content
*For any* Query_Context with EXPLAIN_SYMPTOMS intent, the Response_Generator should produce a response containing both symptom characteristics and associated conditions.

**Validates: Requirements 4.2, 4.3**

### Property 9: No Diagnostic Claims
*For any* generated response, the text should not contain diagnostic phrases such as "you have", "you are diagnosed with", or "you should take".

**Validates: Requirements 4.4, 8.5**

### Property 10: Causation Explanation
*For any* Query_Context with EXPLAIN_CAUSES intent, the Response_Generator should produce a response that distinguishes between direct causes and risk factors using appropriate terminology.

**Validates: Requirements 5.1, 5.2**

### Property 11: Technical Term Explanation
*For any* generated response containing technical medical terms (identified by medical terminology database), the response should provide explanatory context for those terms.

**Validates: Requirements 6.2**

### Property 12: Medical Abbreviation Recognition
*For any* input containing known medical abbreviations (e.g., "BP" for blood pressure, "DM" for diabetes mellitus), the Query_Analyzer should recognize and interpret them correctly.

**Validates: Requirements 6.3**

### Property 13: Terminology Consistency
*For any* generated response, if a medical entity is mentioned multiple times, it should be referred to using consistent terminology throughout the response.

**Validates: Requirements 6.4**

### Property 14: Pipeline Execution Flow
*For any* valid user input, the Medical_Explainer should execute the complete pipeline (Input_Processor → Query_Analyzer → Response_Generator) and return a generated response.

**Validates: Requirements 7.3, 7.4, 10.5**

### Property 15: Uncertainty Indication
*For any* Query_Context with low confidence score (< 0.5), the generated response should contain uncertainty markers such as "may", "possibly", "unclear", or "not fully understood".

**Validates: Requirements 8.2**

### Property 16: Response Length Limit
*For any* generated response, the text length should not exceed a maximum threshold (e.g., 500 tokens or 2000 characters).

**Validates: Requirements 8.4**

### Property 17: Input Validation Error Messages
*For any* invalid input that fails validation, the Input_Processor should return an error message that describes why the input was rejected.

**Validates: Requirements 9.1**

### Property 18: Clarification Request
*For any* input where Query_Analyzer cannot identify any medical entities or intent (all entities list is empty and intent is UNKNOWN), the Medical_Explainer should return a message requesting clarification.

**Validates: Requirements 9.2**

### Property 19: Incomplete Response Detection
*For any* generated response that ends mid-sentence (does not end with proper punctuation: . ! ?), the Response_Generator should detect this as incomplete and handle it appropriately.

**Validates: Requirements 9.4**

### Property 20: Error Logging
*For any* error that occurs during processing (ValidationError, GenerationError, ModelError), the Medical_Explainer should log the error with timestamp and error details.

**Validates: Requirements 9.5**

## Error Handling

### Input Validation Errors

**ValidationError**: Raised when user input fails validation
- Empty or whitespace-only input
- Input exceeding maximum length (e.g., 5000 characters)
- Input containing only special characters with no text

**Error Response Format**:
```python
{
    "error": "ValidationError",
    "message": "Input cannot be empty or contain only whitespace",
    "timestamp": "2024-01-15T10:30:00Z"
}
```

### Query Analysis Errors

**AnalysisError**: Raised when Query_Analyzer cannot extract meaningful context
- No medical entities identified
- Intent cannot be determined
- Input language not supported

**Error Response Format**:
```python
{
    "error": "AnalysisError",
    "message": "Could not identify medical context. Please rephrase your query with specific medical terms.",
    "timestamp": "2024-01-15T10:30:00Z"
}
```

### Model Errors

**ModelError**: Raised when TinyLM model fails
- Model fails to load during initialization
- Model crashes during generation
- Model produces empty output

**Error Response Format**:
```python
{
    "error": "ModelError",
    "message": "Language model failed to generate response. Please try again.",
    "timestamp": "2024-01-15T10:30:00Z"
}
```

**Recovery Strategy**:
- Log error details for debugging
- Retry generation once with adjusted parameters
- If retry fails, return error to user
- Continue accepting new requests (don't crash the service)

### Generation Errors

**GenerationError**: Raised when response generation fails validation
- Response is incomplete (ends mid-sentence)
- Response contains harmful content
- Response exceeds length limit

**Error Response Format**:
```python
{
    "error": "GenerationError",
    "message": "Generated response did not meet quality standards. Please try rephrasing your query.",
    "timestamp": "2024-01-15T10:30:00Z"
}
```

### Error Logging

All errors should be logged with:
- Error type and message
- Timestamp
- User input (sanitized)
- Stack trace (for debugging)
- Component where error occurred

Log format:
```
[2024-01-15 10:30:00] ERROR [InputProcessor] ValidationError: Input cannot be empty
Input: ""
Stack: ...
```

## Testing Strategy

### Dual Testing Approach

The Medical TinyLM Explainer requires both unit testing and property-based testing for comprehensive coverage:

**Unit Tests**: Focus on specific examples, edge cases, and error conditions
- Test specific medical queries with known expected outputs
- Test error handling for specific failure scenarios
- Test integration between components
- Test model loading and initialization

**Property-Based Tests**: Verify universal properties across all inputs
- Test that properties hold for randomly generated inputs
- Verify invariants across the system
- Ensure robustness with diverse input variations
- Each property test should run minimum 100 iterations

### Property-Based Testing Configuration

**Framework**: Use `hypothesis` for Python (or `fast-check` for TypeScript/JavaScript)

**Configuration**:
- Minimum 100 iterations per property test
- Each test must reference its design document property
- Tag format: `# Feature: medical-tinylm-explainer, Property {number}: {property_text}`

**Example Property Test Structure**:
```python
from hypothesis import given, strategies as st

# Feature: medical-tinylm-explainer, Property 2: Whitespace Rejection
@given(st.text().filter(lambda s: s.strip() == ""))
def test_whitespace_rejection(whitespace_input):
    """For any string composed entirely of whitespace, 
    Input_Processor should reject it."""
    processor = InputProcessor()
    with pytest.raises(ValidationError):
        processor.process(whitespace_input)
```

### Unit Testing Strategy

**Input Processor Tests**:
- Test normalization with specific medical terms
- Test validation with edge cases (empty, very long, special characters)
- Test preservation of medical abbreviations

**Query Analyzer Tests**:
- Test entity extraction with known diseases and symptoms
- Test intent classification with example queries
- Test handling of ambiguous queries

**Response Generator Tests**:
- Test prompt construction for each intent type
- Test post-processing and validation
- Test error handling for model failures

**Integration Tests**:
- Test end-to-end pipeline with example queries
- Test error propagation through components
- Test model loading and initialization

### Test Data

**Medical Entity Database** (for testing):
- Common diseases: diabetes, hypertension, asthma, arthritis
- Common symptoms: fever, headache, fatigue, nausea
- Medical abbreviations: BP, DM, HTN, COPD

**Example Queries** (for unit tests):
- "diabetes" (keyword)
- "what causes high blood pressure" (sentence)
- "I have been experiencing headaches and fatigue for the past week" (paragraph)
- "explain the symptoms of asthma" (description request)
- "why do people get arthritis" (causation question)

### Testing Balance

- Avoid writing too many unit tests for input variations
- Property-based tests handle comprehensive input coverage
- Unit tests should focus on:
  - Specific medical domain examples
  - Integration points between components
  - Error conditions and edge cases
  - Model initialization and configuration
- Property tests should focus on:
  - Universal properties that hold for all inputs
  - Invariants (e.g., terminology preservation, response structure)
  - Error handling across diverse inputs

### Model Testing Considerations

**Model Quality Testing**:
- Property tests verify structural correctness (response format, length, content presence)
- Unit tests verify specific medical accuracy with known examples
- Manual review required for medical accuracy validation
- Consider using medical QA datasets for validation (e.g., MedQA, PubMedQA)

**Performance Testing**:
- Measure inference time for typical queries
- Test memory usage with model loaded
- Verify response time meets requirements (e.g., < 5 seconds)

**Safety Testing**:
- Test that harmful content filters work correctly
- Verify no diagnostic claims in responses
- Test handling of sensitive medical topics
