"""
Data models for the Medical TinyLM Explainer system.

This module defines the core data structures used throughout the pipeline:
- NormalizedInput: Represents processed user input
- MedicalEntity: Represents identified medical concepts
- QueryIntent: Enum for query classification
- QueryContext: Represents analyzed query with entities and intent
- GeneratedResponse: Represents the final generated explanation
"""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import List


@dataclass
class NormalizedInput:
    """
    Represents normalized user input after processing.
    
    Attributes:
        original_text: The original user input without modifications
        normalized_text: Cleaned and normalized text for processing
        timestamp: When the input was processed
    """
    original_text: str
    normalized_text: str
    timestamp: datetime


@dataclass
class MedicalEntity:
    """
    Represents a medical entity identified in user input.
    
    Attributes:
        text: Entity text as it appears in the input
        entity_type: Type of entity (disease, symptom, cause, risk_factor)
        confidence: Confidence score for the entity identification (0.0 to 1.0)
        start_pos: Start position of entity in normalized text
        end_pos: End position of entity in normalized text
    """
    text: str
    entity_type: str
    confidence: float
    start_pos: int
    end_pos: int


class QueryIntent(Enum):
    """
    Enum representing the intent of a user query.
    
    Values:
        DESCRIBE_DISEASE: User wants disease description
        EXPLAIN_SYMPTOMS: User wants symptom information
        EXPLAIN_CAUSES: User wants causation information
        GENERAL_INFO: User wants general medical information
        UNKNOWN: Intent could not be determined
    """
    DESCRIBE_DISEASE = "describe_disease"
    EXPLAIN_SYMPTOMS = "explain_symptoms"
    EXPLAIN_CAUSES = "explain_causes"
    GENERAL_INFO = "general_info"
    UNKNOWN = "unknown"


@dataclass
class QueryContext:
    """
    Represents the analyzed context of a user query.
    
    Attributes:
        normalized_input: The normalized input that was analyzed
        entities: List of medical entities identified in the query
        intent: The classified intent of the query
        confidence: Overall confidence in the analysis (0.0 to 1.0)
    """
    normalized_input: NormalizedInput
    entities: List[MedicalEntity]
    intent: QueryIntent
    confidence: float


@dataclass
class GeneratedResponse:
    """
    Represents a generated medical explanation response.
    
    Attributes:
        text: The generated explanation text
        query_context: The query context that led to this response
        generation_time: Time taken to generate the response in seconds
        model_name: Name of the model used for generation
        timestamp: When the response was generated
    """
    text: str
    query_context: QueryContext
    generation_time: float
    model_name: str
    timestamp: datetime
