"""
Property-based tests for the ResponseGenerator component.

These tests verify universal properties that should hold across all valid inputs
using the Hypothesis framework for property-based testing.

Feature: medical-tinylm-explainer
"""

import pytest
import re
from hypothesis import given, strategies as st, settings
from datetime import datetime
from unittest.mock import Mock
from src.response_generator import ResponseGenerator
from src.data_models import (
    NormalizedInput, QueryContext, QueryIntent, MedicalEntity
)
from src.exceptions import GenerationError
from src.tinylm_model import TinyLMModel
from src.medical_entity_database import get_medical_entity_database


# Custom strategies for generating test data

@st.composite
def query_context_with_disease_intent(draw):
    """Generate QueryContext with DESCRIBE_DISEASE intent."""
    medical_db = get_medical_entity_database()
    diseases = medical_db.get_all_disease_names()
    
    disease_name = draw(st.sampled_from(diseases))
    
    normalized_input = NormalizedInput(
        original_text=f"What is {disease_name}?",
        normalized_text=f"what is {disease_name}?",
        timestamp=datetime.now()
    )
    
    entity = MedicalEntity(
        text=disease_name,
        entity_type="disease",
        confidence=draw(st.floats(min_value=0.5, max_value=1.0)),
        start_pos=8,
        end_pos=8 + len(disease_name)
    )
