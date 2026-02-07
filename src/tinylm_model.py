"""
TinyLM Model Wrapper for Medical TinyLM Explainer.

This module provides a wrapper around pre-trained small language models
(TinyLlama, Phi, Qwen, etc.) using the HuggingFace transformers library.

Validates: Requirements 7.1, 7.2, 7.3, 7.4, 7.5
"""

from typing import Optional
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.exceptions import ModelError
from src.logging_config import get_logger

logger = get_logger(__name__)


class TinyLMModel:
    """
    Wrapper class for TinyLM language models.
    
    This class handles loading and inference for small language models
    using the HuggingFace transformers library. It supports various
    small models like TinyLlama-1.1B, Phi-2, Qwen-1.8B, etc.
    
    Validates: Requirements 7.1, 7.2, 7.3, 7.4, 7.5
    """
    
    def __init__(self, model_path: str, device: str = "cpu"):
        """
        Initialize the TinyLM model.
        
        Loads the pre-trained model and tokenizer from the specified path.
        Supports loading from HuggingFace model hub or local paths.
        
        Args:
            model_path: Path to pre-trained model weights (HuggingFace model ID
                       or local path). Examples: "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                       "microsoft/phi-2", "Qwen/Qwen-1_8B"
            device: Device to run model on. Options: "cpu", "cuda", "mps"
                   Default is "cpu"
        
        Raises:
            ModelError: If model fails to load or device is invalid
            
        Validates: Requirements 7.1, 7.2
        """
        self.model_path = model_path
        self.device = self._validate_device(device)
        
        logger.info(f"Loading model from {model_path} on device {self.device}")
        
        try:
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True
            )
            
            # Set padding token if not set
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load model
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
                low_cpu_mem_usage=True
            )
            
            # Move model to device
            self.model.to(self.device)
            self.model.eval()
            
            logger.info(f"Successfully loaded model {model_path}")
            
        except Exception as e:
            error_msg = f"Failed to load model from {model_path}: {str(e)}"
            logger.error(error_msg)
            raise ModelError(error_msg)
    
    def _validate_device(self, device: str) -> str:
        """
        Validate and normalize device string.
        
        Args:
            device: Device string to validate
            
        Returns:
            Validated device string
            
        Raises:
            ModelError: If device is invalid or not available
        """
        device = device.lower()
        
        if device not in ["cpu", "cuda", "mps"]:
            raise ModelError(
                f"Invalid device '{device}'. Must be one of: cpu, cuda, mps"
            )
        
        # Check if CUDA is available when requested
        if device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available, falling back to CPU")
            return "cpu"
        
        # Check if MPS is available when requested (Apple Silicon)
        if device == "mps" and not torch.backends.mps.is_available():
            logger.warning("MPS requested but not available, falling back to CPU")
            return "cpu"
        
        return device
    
    def generate(
        self,
        prompt: str,
        max_tokens: int = 500,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stop_sequences: Optional[list[str]] = None
    ) -> str:
        """
        Generate text based on the input prompt.
        
        Uses the loaded TinyLM model to generate a response to the given prompt.
        Supports configurable generation parameters for controlling output quality.
        
        Args:
            prompt: Input prompt for generation
            max_tokens: Maximum number of tokens to generate. Default is 500
            temperature: Sampling temperature (0.0 to 2.0). Higher values make
                        output more random. Default is 0.7
            top_p: Nucleus sampling parameter (0.0 to 1.0). Default is 0.9
            stop_sequences: Optional list of strings that will stop generation
                          when encountered. Default includes common stop patterns
        
        Returns:
            Generated text response (prompt is excluded from output)
            
        Raises:
            ModelError: If generation fails or produces empty output
            
        Validates: Requirements 7.3, 7.4
        """
        if not prompt or not prompt.strip():
            raise ModelError("Cannot generate from empty prompt")
        
        # Default stop sequences
        if stop_sequences is None:
            stop_sequences = ["\n\n\n", "User:", "Question:", "Human:", "Assistant:"]
        
        logger.debug(f"Generating response for prompt (length: {len(prompt)})")
        
        try:
            # Tokenize input
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048
            ).to(self.device)
            
            input_length = inputs.input_ids.shape[1]
            
            # Generate response
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            
            # Decode output (exclude input prompt)
            generated_ids = outputs[0][input_length:]
            generated_text = self.tokenizer.decode(
                generated_ids,
                skip_special_tokens=True
            )
            
            # Apply stop sequences
            for stop_seq in stop_sequences:
                if stop_seq in generated_text:
                    generated_text = generated_text.split(stop_seq)[0]
            
            # Clean up output
            generated_text = generated_text.strip()
            
            if not generated_text:
                raise ModelError("Model generated empty output")
            
            logger.debug(f"Generated response (length: {len(generated_text)})")
            return generated_text
            
        except ModelError:
            # Re-raise ModelError as-is
            raise
        except Exception as e:
            error_msg = f"Generation failed: {str(e)}"
            logger.error(error_msg)
            raise ModelError(error_msg)
    
    def __repr__(self) -> str:
        """String representation of the model."""
        return f"TinyLMModel(model_path='{self.model_path}', device='{self.device}')"
