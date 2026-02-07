"""
Query Analyzer component for the Medical TinyLM Explainer system.

This module provides the QueryAnalyzer class that extracts medical entities
and intent from normalized user input using pattern matching and keyword
matching against the medical entity database.

Validates: Requirements 2.1, 2.2, 2.3, 2.4, 2.5
"""

import re
from typing import List, Tuple
from src.data_models import NormalizedInput, QueryContext, QueryIntent, MedicalEntity
from src.medical_entity_database import get_medical_entity_database


class QueryAnalyzer:
    """
    Analyzes normalized input to extract medical entities and intent.
    
    The QueryAnalyzer uses pattern matching for intent classification and
    keyword matching against the medical entity database for entity extraction.
    It identifies diseases, symptoms, and medical abbreviations, and classifies
    the query intent (describe, explain causes, explain symptoms, etc.).
    
    Validates: Requirements 2.1, 2.2, 2.3, 2.4, 2.5
    """
    
    def __init__(self):
        """Initialize the QueryAnalyzer with medical entity database."""
        self.medical_db = get_medical_entity_database()
        
        # Intent patterns for classification
        self.intent_patterns = {
            QueryIntent.EXPLAIN_CAUSES: [
                r'\b(what|why)\s+(causes?|leads?\s+to|results?\s+in|triggers?)\b',
                r'\b(causes?|reasons?|etiology)\s+(of|for)\b',
                r'\bwhy\s+(do|does|is|are)\b',
                r'\b(risk\s+factors?|contributing\s+factors?)\b',
            ],
            QueryIntent.EXPLAIN_SYMPTOMS: [
                r'\b(what|which)\s+(are\s+the\s+)?(symptoms?|signs?)\b',
                r'\b(symptoms?|signs?)\s+(of|for)\b',
                r'\bhow\s+(does|do)\s+\w+\s+(feel|present|manifest)\b',
                r'\b(experiencing|having|suffering\s+from)\s+\w+\b',
            ],
            QueryIntent.DESCRIBE_DISEASE: [
                r'\b(what|describe|explain|tell\s+me\s+about)\s+(is|are)?\s*\w+\b',
                r'\b(information|details|facts)\s+(about|on)\b',
                r'\bhow\s+(serious|dangerous|severe)\s+is\b',
            ],
        }
    
    def analyze(self, normalized_input: NormalizedInput) -> QueryContext:
        """
        Extracts medical entities and intent from normalized input.
        
        This method performs:
        1. Intent classification using pattern matching
        2. Entity extraction using keyword matching against medical database
        3. Confidence score calculation based on entities and intent clarity
        
        Args:
            normalized_input: Normalized input from Input Processor
            
        Returns:
            QueryContext containing entities, intent, and confidence score
            
        Validates: Requirements 2.1, 2.2, 2.3, 2.4, 2.5
        """
        # Extract medical entities
        entities = self._extract_entities(normalized_input.normalized_text)
        
        # Classify intent
        intent = self._classify_intent(normalized_input.normalized_text, entities)
        
        # Calculate confidence score
        confidence = self._calculate_confidence(entities, intent)
        
        return QueryContext(
            normalized_input=normalized_input,
            entities=entities,
            intent=intent,
            confidence=confidence
        )
    
    def _extract_entities(self, text: str) -> List[MedicalEntity]:
        """
        Extract medical entities from text using keyword matching.
        
        This method:
        1. Expands medical abbreviations
        2. Matches diseases and symptoms from the medical database
        3. Extracts entity positions and types
        4. Handles multi-word entities
        5. Handles plural forms of entities
        
        Args:
            text: Normalized text to analyze
            
        Returns:
            List of MedicalEntity objects with positions and types
            
        Validates: Requirements 2.1, 2.2, 2.4, 6.3
        """
        entities = []
        text_lower = text.lower()
        
        # First, expand abbreviations and add them as entities
        words = text_lower.split()
        for i, word in enumerate(words):
            # Remove punctuation for abbreviation matching
            clean_word = re.sub(r'[^\w]', '', word)
            if self.medical_db.is_abbreviation(clean_word):
                expanded = self.medical_db.expand_abbreviation(clean_word)
                # Find position in original text
                start_pos = text_lower.find(word)
                if start_pos != -1:
                    end_pos = start_pos + len(word)
                    # Determine entity type from expanded form
                    entity_type = self.medical_db.get_entity_type(expanded)
                    if entity_type is None:
                        entity_type = "abbreviation"
                    
                    entities.append(MedicalEntity(
                        text=word,
                        entity_type=entity_type,
                        confidence=0.95,  # High confidence for abbreviations
                        start_pos=start_pos,
                        end_pos=end_pos
                    ))
        
        # Extract diseases
        disease_names = self.medical_db.get_all_disease_names()
        for disease_name in disease_names:
            # Find all occurrences of this disease in the text (exact match)
            for match in re.finditer(r'\b' + re.escape(disease_name) + r'\b', text_lower):
                start_pos = match.start()
                end_pos = match.end()
                
                # Check if this position is already covered by an entity
                if not self._is_position_covered(entities, start_pos, end_pos):
                    entities.append(MedicalEntity(
                        text=text[start_pos:end_pos],
                        entity_type="disease",
                        confidence=0.9,
                        start_pos=start_pos,
                        end_pos=end_pos
                    ))
            
            # Also try plural form (simple 's' suffix)
            plural_pattern = r'\b' + re.escape(disease_name) + r's\b'
            for match in re.finditer(plural_pattern, text_lower):
                start_pos = match.start()
                end_pos = match.end()
                
                if not self._is_position_covered(entities, start_pos, end_pos):
                    entities.append(MedicalEntity(
                        text=text[start_pos:end_pos],
                        entity_type="disease",
                        confidence=0.85,  # Slightly lower confidence for plural
                        start_pos=start_pos,
                        end_pos=end_pos
                    ))
        
        # Extract symptoms
        symptom_names = self.medical_db.get_all_symptom_names()
        for symptom_name in symptom_names:
            # Find all occurrences of this symptom in the text (exact match)
            for match in re.finditer(r'\b' + re.escape(symptom_name) + r'\b', text_lower):
                start_pos = match.start()
                end_pos = match.end()
                
                # Check if this position is already covered by an entity
                if not self._is_position_covered(entities, start_pos, end_pos):
                    entities.append(MedicalEntity(
                        text=text[start_pos:end_pos],
                        entity_type="symptom",
                        confidence=0.9,
                        start_pos=start_pos,
                        end_pos=end_pos
                    ))
            
            # Also try plural form (simple 's' suffix)
            plural_pattern = r'\b' + re.escape(symptom_name) + r's\b'
            for match in re.finditer(plural_pattern, text_lower):
                start_pos = match.start()
                end_pos = match.end()
                
                if not self._is_position_covered(entities, start_pos, end_pos):
                    entities.append(MedicalEntity(
                        text=text[start_pos:end_pos],
                        entity_type="symptom",
                        confidence=0.85,  # Slightly lower confidence for plural
                        start_pos=start_pos,
                        end_pos=end_pos
                    ))
        
        # Sort entities by position
        entities.sort(key=lambda e: e.start_pos)
        
        return entities
    
    def _is_position_covered(self, entities: List[MedicalEntity], start: int, end: int) -> bool:
        """
        Check if a text position is already covered by an existing entity.
        
        Args:
            entities: List of existing entities
            start: Start position to check
            end: End position to check
            
        Returns:
            True if position overlaps with an existing entity
        """
        for entity in entities:
            # Check for overlap
            if (start >= entity.start_pos and start < entity.end_pos) or \
               (end > entity.start_pos and end <= entity.end_pos) or \
               (start <= entity.start_pos and end >= entity.end_pos):
                return True
        return False
    
    def _classify_intent(self, text: str, entities: List[MedicalEntity]) -> QueryIntent:
        """
        Classify the intent of the query using pattern matching.
        
        This method matches the text against intent patterns to determine
        what type of information the user is seeking.
        
        Args:
            text: Normalized text to analyze
            entities: Extracted medical entities (used for context)
            
        Returns:
            QueryIntent enum value
            
        Validates: Requirements 2.3
        """
        text_lower = text.lower()
        
        # Check each intent pattern
        for intent, patterns in self.intent_patterns.items():
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    return intent
        
        # If we have entities but no clear intent pattern, classify based on entity types
        if entities:
            # If we have disease entities, default to DESCRIBE_DISEASE
            disease_entities = [e for e in entities if e.entity_type == "disease"]
            symptom_entities = [e for e in entities if e.entity_type == "symptom"]
            
            if disease_entities and not symptom_entities:
                return QueryIntent.DESCRIBE_DISEASE
            elif symptom_entities and not disease_entities:
                return QueryIntent.EXPLAIN_SYMPTOMS
            elif disease_entities and symptom_entities:
                # Both present, default to general info
                return QueryIntent.GENERAL_INFO
            else:
                return QueryIntent.GENERAL_INFO
        
        # No entities and no clear pattern
        return QueryIntent.UNKNOWN
    
    def _calculate_confidence(self, entities: List[MedicalEntity], intent: QueryIntent) -> float:
        """
        Calculate overall confidence score for the query analysis.
        
        Confidence is based on:
        - Number of entities identified (more entities = higher confidence)
        - Intent clarity (known intent = higher confidence)
        - Entity confidence scores
        
        Args:
            entities: List of extracted entities
            intent: Classified intent
            
        Returns:
            Confidence score between 0.0 and 1.0
            
        Validates: Requirements 2.5
        """
        # Base confidence from intent
        if intent == QueryIntent.UNKNOWN:
            intent_confidence = 0.2
        else:
            intent_confidence = 0.8  # Increased from 0.7 for clearer intent signals
        
        # Entity confidence contribution
        if not entities:
            entity_confidence = 0.0
        else:
            # Average entity confidence
            avg_entity_confidence = sum(e.confidence for e in entities) / len(entities)
            # Scale by number of entities (more entities = higher confidence, up to a point)
            entity_count_factor = min(len(entities) / 3.0, 1.0)
            entity_confidence = avg_entity_confidence * entity_count_factor
        
        # Weighted combination: 40% intent, 60% entities
        overall_confidence = (0.4 * intent_confidence) + (0.6 * entity_confidence)
        
        # Ensure confidence is between 0.0 and 1.0
        return max(0.0, min(1.0, overall_confidence))
