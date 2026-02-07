"""
Unit tests for the TinyLMModel component.

Tests the model loading and generation functionality of the TinyLMModel class.

Note: These tests use mocking to avoid requiring actual model downloads.
For integration testing with real models, use a separate test suite.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import torch
from src.tinylm_model import TinyLMModel
from src.exceptions import ModelError


class TestTinyLMModelInitialization:
    """Test suite for TinyLMModel initialization."""
    
    @patch('src.tinylm_model.AutoTokenizer')
    @patch('src.tinylm_model.AutoModelForCausalLM')
    def test_successful_model_initialization_cpu(self, mock_model_class, mock_tokenizer_class):
        """Test successful model initialization on CPU."""
        # Setup mocks
        mock_tokenizer = Mock()
        mock_tokenizer.pad_token = None
        mock_tokenizer.eos_token = "<eos>"
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        
        mock_model = Mock()
        mock_model_class.from_pretrained.return_value = mock_model
        
        # Initialize model
        model = TinyLMModel(model_path="test/model", device="cpu")
        
        # Verify initialization
        assert model.model_path == "test/model"
        assert model.device == "cpu"
        assert model.tokenizer == mock_tokenizer
        assert model.model == mock_model
        
        # Verify model was loaded correctly
        mock_tokenizer_class.from_pretrained.assert_called_once_with(
            "test/model",
            trust_remote_code=True
        )
        mock_model_class.from_pretrained.assert_called_once()
        mock_model.to.assert_called_once_with("cpu")
        mock_model.eval.assert_called_once()
    
    @patch('src.tinylm_model.AutoTokenizer')
    @patch('src.tinylm_model.AutoModelForCausalLM')
    @patch('src.tinylm_model.torch.cuda.is_available', return_value=True)
    def test_successful_model_initialization_cuda(self, mock_cuda, mock_model_class, mock_tokenizer_class):
        """Test successful model initialization on CUDA."""
        # Setup mocks
        mock_tokenizer = Mock()
        mock_tokenizer.pad_token = "<pad>"
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        
        mock_model = Mock()
        mock_model_class.from_pretrained.return_value = mock_model
        
        # Initialize model
        model = TinyLMModel(model_path="test/model", device="cuda")
        
        # Verify device is cuda
        assert model.device == "cuda"
        mock_model.to.assert_called_once_with("cuda")
    
    @patch('src.tinylm_model.AutoTokenizer')
    @patch('src.tinylm_model.AutoModelForCausalLM')
    @patch('src.tinylm_model.torch.backends.mps.is_available', return_value=True)
    def test_successful_model_initialization_mps(self, mock_mps, mock_model_class, mock_tokenizer_class):
        """Test successful model initialization on MPS (Apple Silicon)."""
        # Setup mocks
        mock_tokenizer = Mock()
        mock_tokenizer.pad_token = "<pad>"
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        
        mock_model = Mock()
        mock_model_class.from_pretrained.return_value = mock_model
        
        # Initialize model
        model = TinyLMModel(model_path="test/model", device="mps")
        
        # Verify device is mps
        assert model.device == "mps"
        mock_model.to.assert_called_once_with("mps")
    
    @patch('src.tinylm_model.AutoTokenizer')
    @patch('src.tinylm_model.AutoModelForCausalLM')
    def test_pad_token_set_when_none(self, mock_model_class, mock_tokenizer_class):
        """Test that pad_token is set to eos_token when None."""
        # Setup mocks
        mock_tokenizer = Mock()
        mock_tokenizer.pad_token = None
        mock_tokenizer.eos_token = "<eos>"
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        
        mock_model = Mock()
        mock_model_class.from_pretrained.return_value = mock_model
        
        # Initialize model
        model = TinyLMModel(model_path="test/model", device="cpu")
        
        # Verify pad_token was set
        assert model.tokenizer.pad_token == "<eos>"
    
    def test_invalid_device_raises_error(self):
        """Test that invalid device raises ModelError."""
        with pytest.raises(ModelError) as exc_info:
            TinyLMModel(model_path="test/model", device="invalid")
        
        assert "Invalid device" in str(exc_info.value)
        assert "invalid" in str(exc_info.value)
    
    @patch('src.tinylm_model.AutoTokenizer')
    @patch('src.tinylm_model.AutoModelForCausalLM')
    @patch('src.tinylm_model.torch.cuda.is_available', return_value=False)
    def test_cuda_fallback_to_cpu(self, mock_cuda, mock_model_class, mock_tokenizer_class):
        """Test that CUDA falls back to CPU when not available."""
        # Setup mocks
        mock_tokenizer = Mock()
        mock_tokenizer.pad_token = "<pad>"
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        
        mock_model = Mock()
        mock_model_class.from_pretrained.return_value = mock_model
        
        # Initialize model with cuda (should fallback to cpu)
        model = TinyLMModel(model_path="test/model", device="cuda")
        
        # Verify fallback to cpu
        assert model.device == "cpu"
        mock_model.to.assert_called_once_with("cpu")
    
    @patch('src.tinylm_model.AutoTokenizer')
    @patch('src.tinylm_model.AutoModelForCausalLM')
    @patch('src.tinylm_model.torch.backends.mps.is_available', return_value=False)
    def test_mps_fallback_to_cpu(self, mock_mps, mock_model_class, mock_tokenizer_class):
        """Test that MPS falls back to CPU when not available."""
        # Setup mocks
        mock_tokenizer = Mock()
        mock_tokenizer.pad_token = "<pad>"
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        
        mock_model = Mock()
        mock_model_class.from_pretrained.return_value = mock_model
        
        # Initialize model with mps (should fallback to cpu)
        model = TinyLMModel(model_path="test/model", device="mps")
        
        # Verify fallback to cpu
        assert model.device == "cpu"
        mock_model.to.assert_called_once_with("cpu")
    
    @patch('src.tinylm_model.AutoTokenizer')
    @patch('src.tinylm_model.AutoModelForCausalLM')
    def test_model_loading_error_raises_model_error(self, mock_model_class, mock_tokenizer_class):
        """Test that model loading errors raise ModelError."""
        # Setup mocks to raise exception
        mock_tokenizer_class.from_pretrained.side_effect = Exception("Model not found")
        
        # Attempt to initialize model
        with pytest.raises(ModelError) as exc_info:
            TinyLMModel(model_path="invalid/model", device="cpu")
        
        assert "Failed to load model" in str(exc_info.value)
        assert "invalid/model" in str(exc_info.value)
    
    @patch('src.tinylm_model.AutoTokenizer')
    @patch('src.tinylm_model.AutoModelForCausalLM')
    def test_tokenizer_loading_error_raises_model_error(self, mock_model_class, mock_tokenizer_class):
        """Test that tokenizer loading errors raise ModelError."""
        # Setup mocks to raise exception
        mock_tokenizer_class.from_pretrained.side_effect = RuntimeError("Tokenizer error")
        
        # Attempt to initialize model
        with pytest.raises(ModelError) as exc_info:
            TinyLMModel(model_path="test/model", device="cpu")
        
        assert "Failed to load model" in str(exc_info.value)


class TestTinyLMModelGeneration:
    """Test suite for TinyLMModel generation."""
    
    def setup_method(self):
        """Set up test fixtures."""
        # Create a mock model
        with patch('src.tinylm_model.AutoTokenizer'), \
             patch('src.tinylm_model.AutoModelForCausalLM'):
            
            self.model = TinyLMModel(model_path="test/model", device="cpu")
            
            # Setup mock tokenizer
            self.model.tokenizer = Mock()
            self.model.tokenizer.pad_token_id = 0
            self.model.tokenizer.eos_token_id = 1
            
            # Setup mock model
            self.model.model = Mock()
    
    def test_generate_with_valid_prompt(self):
        """Test generation with valid prompt."""
        prompt = "Explain diabetes"
        
        # Setup mock tokenizer - create a mock object that behaves like BatchEncoding
        mock_inputs = MagicMock()
        mock_inputs.input_ids = torch.tensor([[1, 2, 3, 4]])
        mock_inputs.attention_mask = torch.tensor([[1, 1, 1, 1]])
        mock_inputs.to.return_value = mock_inputs
        # Make it unpackable with **
        mock_inputs.keys.return_value = ['input_ids', 'attention_mask']
        mock_inputs.__getitem__.side_effect = lambda k: mock_inputs.input_ids if k == 'input_ids' else mock_inputs.attention_mask
        self.model.tokenizer.return_value = mock_inputs
        
        # Setup mock generation
        mock_output = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        self.model.model.generate.return_value = mock_output
        
        # Setup mock decode
        self.model.tokenizer.decode.return_value = "Diabetes is a chronic condition."
        
        # Generate response
        result = self.model.generate(prompt)
        
        # Verify result
        assert isinstance(result, str)
        assert len(result) > 0
        assert result == "Diabetes is a chronic condition."
    
    def test_generate_with_custom_parameters(self):
        """Test generation with custom parameters."""
        prompt = "Explain hypertension"
        
        # Setup mocks
        mock_inputs = MagicMock()
        mock_inputs.input_ids = torch.tensor([[1, 2, 3]])
        mock_inputs.attention_mask = torch.tensor([[1, 1, 1]])
        mock_inputs.to.return_value = mock_inputs
        mock_inputs.keys.return_value = ['input_ids', 'attention_mask']
        mock_inputs.__getitem__.side_effect = lambda k: mock_inputs.input_ids if k == 'input_ids' else mock_inputs.attention_mask
        self.model.tokenizer.return_value = mock_inputs
        
        mock_output = torch.tensor([[1, 2, 3, 4, 5]])
        self.model.model.generate.return_value = mock_output
        
        self.model.tokenizer.decode.return_value = "Hypertension is high blood pressure."
        
        # Generate with custom parameters
        result = self.model.generate(
            prompt,
            max_tokens=300,
            temperature=0.5,
            top_p=0.95
        )
        
        # Verify generation was called with correct parameters
        self.model.model.generate.assert_called_once()
        call_kwargs = self.model.model.generate.call_args[1]
        assert call_kwargs['max_new_tokens'] == 300
        assert call_kwargs['temperature'] == 0.5
        assert call_kwargs['top_p'] == 0.95
    
    def test_generate_with_stop_sequences(self):
        """Test that stop sequences truncate output."""
        prompt = "Explain asthma"
        
        # Setup mocks
        mock_inputs = MagicMock()
        mock_inputs.input_ids = torch.tensor([[1, 2]])
        mock_inputs.attention_mask = torch.tensor([[1, 1]])
        mock_inputs.to.return_value = mock_inputs
        mock_inputs.keys.return_value = ['input_ids', 'attention_mask']
        mock_inputs.__getitem__.side_effect = lambda k: mock_inputs.input_ids if k == 'input_ids' else mock_inputs.attention_mask
        self.model.tokenizer.return_value = mock_inputs
        
        mock_output = torch.tensor([[1, 2, 3, 4]])
        self.model.model.generate.return_value = mock_output
        
        # Return text with stop sequence
        self.model.tokenizer.decode.return_value = "Asthma is a respiratory condition.\n\n\nUser: What else?"
        
        # Generate response
        result = self.model.generate(prompt)
        
        # Verify stop sequence was applied
        assert "User:" not in result
        assert result == "Asthma is a respiratory condition."
    
    def test_generate_with_custom_stop_sequences(self):
        """Test generation with custom stop sequences."""
        prompt = "Explain diabetes"
        
        # Setup mocks
        mock_inputs = MagicMock()
        mock_inputs.input_ids = torch.tensor([[1, 2]])
        mock_inputs.attention_mask = torch.tensor([[1, 1]])
        mock_inputs.to.return_value = mock_inputs
        mock_inputs.keys.return_value = ['input_ids', 'attention_mask']
        mock_inputs.__getitem__.side_effect = lambda k: mock_inputs.input_ids if k == 'input_ids' else mock_inputs.attention_mask
        self.model.tokenizer.return_value = mock_inputs
        
        mock_output = torch.tensor([[1, 2, 3, 4]])
        self.model.model.generate.return_value = mock_output
        
        self.model.tokenizer.decode.return_value = "Diabetes is a condition. STOP More text here."
        
        # Generate with custom stop sequence
        result = self.model.generate(prompt, stop_sequences=["STOP"])
        
        # Verify custom stop sequence was applied
        assert "STOP" not in result
        assert result == "Diabetes is a condition."
    
    def test_generate_empty_prompt_raises_error(self):
        """Test that empty prompt raises ModelError."""
        with pytest.raises(ModelError) as exc_info:
            self.model.generate("")
        
        assert "empty prompt" in str(exc_info.value).lower()
    
    def test_generate_whitespace_prompt_raises_error(self):
        """Test that whitespace-only prompt raises ModelError."""
        with pytest.raises(ModelError) as exc_info:
            self.model.generate("   ")
        
        assert "empty prompt" in str(exc_info.value).lower()
    
    def test_generate_empty_output_raises_error(self):
        """Test that empty model output raises ModelError."""
        prompt = "Explain diabetes"
        
        # Setup mocks
        mock_inputs = MagicMock()
        mock_inputs.input_ids = torch.tensor([[1, 2]])
        mock_inputs.attention_mask = torch.tensor([[1, 1]])
        mock_inputs.to.return_value = mock_inputs
        mock_inputs.keys.return_value = ['input_ids', 'attention_mask']
        mock_inputs.__getitem__.side_effect = lambda k: mock_inputs.input_ids if k == 'input_ids' else mock_inputs.attention_mask
        self.model.tokenizer.return_value = mock_inputs
        
        mock_output = torch.tensor([[1, 2]])  # No new tokens
        self.model.model.generate.return_value = mock_output
        
        self.model.tokenizer.decode.return_value = ""
        
        # Generate response
        with pytest.raises(ModelError) as exc_info:
            self.model.generate(prompt)
        
        assert "empty output" in str(exc_info.value).lower()
    
    def test_generate_model_error_raises_model_error(self):
        """Test that model generation errors raise ModelError."""
        prompt = "Explain diabetes"
        
        # Setup mocks
        mock_inputs = MagicMock()
        mock_inputs.input_ids = torch.tensor([[1, 2]])
        mock_inputs.attention_mask = torch.tensor([[1, 1]])
        mock_inputs.to.return_value = mock_inputs
        mock_inputs.keys.return_value = ['input_ids', 'attention_mask']
        mock_inputs.__getitem__.side_effect = lambda k: mock_inputs.input_ids if k == 'input_ids' else mock_inputs.attention_mask
        self.model.tokenizer.return_value = mock_inputs
        
        # Make generate raise an exception
        self.model.model.generate.side_effect = RuntimeError("CUDA out of memory")
        
        # Generate response
        with pytest.raises(ModelError) as exc_info:
            self.model.generate(prompt)
        
        assert "Generation failed" in str(exc_info.value)
    
    def test_generate_strips_whitespace(self):
        """Test that generated output is stripped of leading/trailing whitespace."""
        prompt = "Explain diabetes"
        
        # Setup mocks
        mock_inputs = MagicMock()
        mock_inputs.input_ids = torch.tensor([[1, 2]])
        mock_inputs.attention_mask = torch.tensor([[1, 1]])
        mock_inputs.to.return_value = mock_inputs
        mock_inputs.keys.return_value = ['input_ids', 'attention_mask']
        mock_inputs.__getitem__.side_effect = lambda k: mock_inputs.input_ids if k == 'input_ids' else mock_inputs.attention_mask
        self.model.tokenizer.return_value = mock_inputs
        
        mock_output = torch.tensor([[1, 2, 3, 4]])
        self.model.model.generate.return_value = mock_output
        
        # Return text with extra whitespace
        self.model.tokenizer.decode.return_value = "  \n  Diabetes is a condition.  \n  "
        
        # Generate response
        result = self.model.generate(prompt)
        
        # Verify whitespace was stripped
        assert result == "Diabetes is a condition."


class TestTinyLMModelRepr:
    """Test suite for TinyLMModel string representation."""
    
    @patch('src.tinylm_model.AutoTokenizer')
    @patch('src.tinylm_model.AutoModelForCausalLM')
    def test_repr(self, mock_model_class, mock_tokenizer_class):
        """Test string representation of model."""
        # Setup mocks
        mock_tokenizer = Mock()
        mock_tokenizer.pad_token = "<pad>"
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        
        mock_model = Mock()
        mock_model_class.from_pretrained.return_value = mock_model
        
        # Initialize model
        model = TinyLMModel(model_path="test/model", device="cpu")
        
        # Check repr
        repr_str = repr(model)
        assert "TinyLMModel" in repr_str
        assert "test/model" in repr_str
        assert "cpu" in repr_str
