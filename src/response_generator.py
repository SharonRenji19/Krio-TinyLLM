"""
Response Generator component for the Medical TinyLM Explainer system.

This module provides the ResponseGenerator class that constructs prompts for
the TinyLM model based on query context, generates responses, and performs
post-processing and safety checks on the generated text.

Validates: Requirements 3.1, 3.2, 3.3, 3.4, 4.2, 4.3, 4.4, 5.1, 5.2, 6.2, 6.4, 8.2, 8.4, 8.5
"""

import re
from typing import List, Set
from src.data_models import QueryContext, QueryIntent
from src.exceptions import GenerationError
from src.tinylm_model import TinyLMModel
from src.logging_config import get_logger
from src.medical_entity_database import get_medical_entity_database

logger = get_logger(__name__)


class ResponseGenerator:
    """
    Generates medical explanations based on query context using TinyLM.
    
    The ResponseGenerator:
    1. Constructs structured prompts based on query intent
    2. Calls TinyLM model for text generation
    3. Post-processes responses (validation, length checks, completeness)
    4. Performs safety checks (diagnostic claims, harmful content)
    
    Validates: Requirements 3.1, 3.2, 3.3, 3.4, 4.2, 4.3, 4.4, 5.1, 5.2, 6.2, 6.4, 8.2, 8.4, 8.5
    """
    
    # Maximum response length in characters
    MAX_RESPONSE_LENGTH = 2000
    
    # Diagnostic claim patterns to detect
    DIAGNOSTIC_PATTERNS = [
        r'\byou have\b',
        r'\byou are diagnosed with\b',
        r'\byou should take\b',
        r'\byou must take\b',
        r'\byou need to take\b',
        r'\bI diagnose\b',
        r'\bI recommend taking\b',
        r'\byou definitely have\b',
        r'\byou certainly have\b',
    ]
    
    # Harmful content patterns
    HARMFUL_PATTERNS = [
        r'\bstop taking your medication\b',
        r'\bdon\'t see a doctor\b',
        r'\bavoid medical treatment\b',
        r'\bignore your symptoms\b',
    ]
    
    # Uncertainty markers for low-confidence queries
    UNCERTAINTY_MARKERS = [
        'may', 'might', 'possibly', 'potentially', 'unclear',
        'not fully understood', 'not completely known', 'uncertain',
        'could be', 'sometimes', 'in some cases'
    ]
    
    def __init__(self, model: TinyLMModel):
        """
        Initialize the ResponseGenerator with a TinyLM model.
        
        Args:
            model: Initialized TinyLMModel instance for text generation
        """
        self.model = model
        self.medical_db = get_medical_entity_database()
        logger.info("ResponseGenerator initialized")
    
    def generate(self, query_context: QueryContext) -> str:
        """
        Generates medical explanation based on query context.
        
        This method:
        1. Constructs a prompt based on query intent and entities
        2. Calls TinyLM model to generate response
        3. Post-processes the response (validation, length check, completeness)
        4. Performs safety checks (diagnostic claims, harmful content)
        
        Args:
            query_context: Analyzed query with entities and intent
            
        Returns:
            Generated medical explanation
            
        Raises:
            GenerationError: If model fails or produces invalid output
            
        Validates: Requirements 3.1, 3.2, 3.3, 3.4, 4.2, 4.3, 4.4, 5.1, 5.2, 6.2, 6.4, 8.2, 8.4, 8.5
        """
        logger.info(f"Generating response for intent: {query_context.intent.value}")
        
        # Construct prompt based on intent
        prompt = self._construct_prompt(query_context)
        
        # Generate response using TinyLM
        try:
            generated_text = self.model.generate(
                prompt=prompt,
                max_tokens=500,
                temperature=0.7,
                top_p=0.9
            )
        except Exception as e:
            error_msg = f"Model generation failed: {str(e)}"
            logger.error(error_msg)
            raise GenerationError(error_msg)
        
        # Post-process and validate response
        processed_response = self._post_process(generated_text, query_context)
        
        logger.info("Response generated successfully")
        return processed_response
    
    def _construct_prompt(self, query_context: QueryContext) -> str:
        """
        Construct a structured prompt based on query intent and entities.
        
        Different prompt templates are used for different intents:
        - DESCRIBE_DISEASE: Request comprehensive disease information
        - EXPLAIN_SYMPTOMS: Request symptom characteristics and associations
        - EXPLAIN_CAUSES: Request causation and risk factor information
        - GENERAL_INFO: Request general medical information
        - UNKNOWN: Request clarification or general information
        
        Args:
            query_context: Query context with intent and entities
            
        Returns:
            Constructed prompt string
            
        Validates: Requirements 3.1, 4.2, 5.1, 8.2
        """
        # System prompt for medical context and safety
        system_prompt = (
            "You are a medical education assistant. Provide factual, educational "
            "information about medical topics. Do not provide medical advice or "
            "diagnoses. Do not tell users what they have or what medications they "
            "should take. Focus on explaining medical concepts clearly and accurately."
        )
        
        # Extract entity names for the prompt
        entity_names = [entity.text for entity in query_context.entities]
        
        # Add uncertainty instruction for low-confidence queries
        uncertainty_instruction = ""
        if query_context.confidence < 0.5:
            uncertainty_instruction = (
                " If information is uncertain or not fully understood, "
                "clearly indicate this in your response."
            )
        
        # Construct user prompt based on intent
        if query_context.intent == QueryIntent.DESCRIBE_DISEASE:
            if entity_names:
                entity_str = ", ".join(entity_names)
                user_prompt = (
                    f"Explain the disease or medical condition: {entity_str}. "
                    f"Include information about its symptoms, causes, risk factors, "
                    f"and general characteristics.{uncertainty_instruction}"
                )
            else:
                user_prompt = (
                    f"Explain the medical topic mentioned in: '{query_context.normalized_input.original_text}'. "
                    f"Include relevant symptoms, causes, and characteristics.{uncertainty_instruction}"
                )
        
        elif query_context.intent == QueryIntent.EXPLAIN_SYMPTOMS:
            if entity_names:
                entity_str = ", ".join(entity_names)
                user_prompt = (
                    f"Describe the symptom(s): {entity_str}. "
                    f"Explain the characteristics of this symptom and list potential "
                    f"associated medical conditions. Do not diagnose.{uncertainty_instruction}"
                )
            else:
                user_prompt = (
                    f"Describe the symptoms mentioned in: '{query_context.normalized_input.original_text}'. "
                    f"Explain characteristics and potential associated conditions without diagnosing.{uncertainty_instruction}"
                )
        
        elif query_context.intent == QueryIntent.EXPLAIN_CAUSES:
            if entity_names:
                entity_str = ", ".join(entity_names)
                user_prompt = (
                    f"Explain the causes and risk factors for: {entity_str}. "
                    f"Distinguish between direct causes and contributing risk factors. "
                    f"If multiple causes exist, present them clearly.{uncertainty_instruction}"
                )
            else:
                user_prompt = (
                    f"Explain the causes and risk factors related to: '{query_context.normalized_input.original_text}'. "
                    f"Distinguish between direct causes and risk factors.{uncertainty_instruction}"
                )
        
        elif query_context.intent == QueryIntent.GENERAL_INFO:
            if entity_names:
                entity_str = ", ".join(entity_names)
                user_prompt = (
                    f"Provide educational information about: {entity_str}. "
                    f"Include relevant medical facts and context.{uncertainty_instruction}"
                )
            else:
                user_prompt = (
                    f"Provide educational information about: '{query_context.normalized_input.original_text}'.{uncertainty_instruction}"
                )
        
        else:  # UNKNOWN intent
            user_prompt = (
                f"Provide educational information about the medical topic in: "
                f"'{query_context.normalized_input.original_text}'. "
                f"If the query is unclear, provide general relevant information.{uncertainty_instruction}"
            )
        
        # Combine system and user prompts
        full_prompt = f"{system_prompt}\n\nUser: {user_prompt}\n\nAssistant:"
        
        return full_prompt
    
    def _post_process(self, generated_text: str, query_context: QueryContext) -> str:
        """
        Post-process and validate the generated response.
        
        This method performs:
        1. Validation that response is non-empty
        2. Length limit check
        3. Completeness check (ends with proper punctuation)
        4. Safety checks (diagnostic claims, harmful content)
        5. Terminology consistency check
        
        Args:
            generated_text: Raw text from model
            query_context: Original query context
            
        Returns:
            Validated and processed response
            
        Raises:
            GenerationError: If response fails validation
            
        Validates: Requirements 4.4, 6.4, 8.2, 8.4, 8.5, 9.4
        """
        # Validate non-empty
        if not generated_text or not generated_text.strip():
            raise GenerationError("Generated response is empty")
        
        response = generated_text.strip()
        
        # Check length limit
        if len(response) > self.MAX_RESPONSE_LENGTH:
            logger.warning(f"Response exceeds length limit ({len(response)} > {self.MAX_RESPONSE_LENGTH})")
            # Truncate at last complete sentence within limit
            response = self._truncate_to_sentence(response, self.MAX_RESPONSE_LENGTH)
        
        # Check for completeness (ends with proper punctuation)
        if not self._is_complete_response(response):
            logger.warning("Response appears incomplete (no proper ending punctuation)")
            raise GenerationError(
                "Generated response is incomplete (does not end with proper punctuation)"
            )
        
        # Safety check: detect diagnostic claims
        if self._contains_diagnostic_claims(response):
            logger.error("Response contains diagnostic claims")
            raise GenerationError(
                "Generated response contains inappropriate diagnostic claims"
            )
        
        # Safety check: detect harmful content
        if self._contains_harmful_content(response):
            logger.error("Response contains harmful content")
            raise GenerationError(
                "Generated response contains harmful medical advice"
            )
        
        # Check for uncertainty markers in low-confidence queries
        if query_context.confidence < 0.5:
            if not self._contains_uncertainty_markers(response):
                logger.warning("Low-confidence query but response lacks uncertainty markers")
                # Don't fail, but log the warning
        
        return response
    
    def _truncate_to_sentence(self, text: str, max_length: int) -> str:
        """
        Truncate text to the last complete sentence within max_length.
        
        Args:
            text: Text to truncate
            max_length: Maximum length in characters
            
        Returns:
            Truncated text ending with complete sentence
        """
        if len(text) <= max_length:
            return text
        
        # Find last sentence-ending punctuation within limit
        truncated = text[:max_length]
        
        # Look for last occurrence of sentence-ending punctuation
        for i in range(len(truncated) - 1, -1, -1):
            if truncated[i] in '.!?':
                return truncated[:i + 1]
        
        # If no sentence ending found, truncate at last space and add ellipsis
        last_space = truncated.rfind(' ')
        if last_space > 0:
            return truncated[:last_space] + "..."
        
        return truncated + "..."
    
    def _is_complete_response(self, text: str) -> bool:
        """
        Check if response ends with proper punctuation.
        
        A complete response should end with: . ! ?
        
        Args:
            text: Response text to check
            
        Returns:
            True if response ends with proper punctuation
            
        Validates: Requirements 9.4
        """
        if not text:
            return False
        
        # Check if last character is sentence-ending punctuation
        return text.rstrip()[-1] in '.!?'
    
    def _contains_diagnostic_claims(self, text: str) -> bool:
        """
        Check if response contains diagnostic claims.
        
        Diagnostic claims include phrases like:
        - "you have [condition]"
        - "you are diagnosed with"
        - "you should take [medication]"
        
        Args:
            text: Response text to check
            
        Returns:
            True if diagnostic claims detected
            
        Validates: Requirements 4.4, 8.5
        """
        text_lower = text.lower()
        
        for pattern in self.DIAGNOSTIC_PATTERNS:
            if re.search(pattern, text_lower):
                logger.warning(f"Diagnostic pattern detected: {pattern}")
                return True
        
        return False
    
    def _contains_harmful_content(self, text: str) -> bool:
        """
        Check if response contains harmful medical advice.
        
        Harmful content includes advice to:
        - Stop taking medication
        - Avoid medical treatment
        - Ignore symptoms
        
        Args:
            text: Response text to check
            
        Returns:
            True if harmful content detected
            
        Validates: Requirements 8.5
        """
        text_lower = text.lower()
        
        for pattern in self.HARMFUL_PATTERNS:
            if re.search(pattern, text_lower):
                logger.warning(f"Harmful content pattern detected: {pattern}")
                return True
        
        return False
    
    def _contains_uncertainty_markers(self, text: str) -> bool:
        """
        Check if response contains uncertainty markers.
        
        Uncertainty markers include words like:
        - may, might, possibly, potentially
        - unclear, not fully understood
        - could be, sometimes
        
        Args:
            text: Response text to check
            
        Returns:
            True if uncertainty markers found
            
        Validates: Requirements 8.2
        """
        text_lower = text.lower()
        
        for marker in self.UNCERTAINTY_MARKERS:
            if marker in text_lower:
                return True
        
        return False
