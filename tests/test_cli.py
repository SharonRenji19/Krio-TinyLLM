"""
Unit tests for the command-line interface.

This module tests the CLI functionality including:
- Argument parsing
- Error handling
- Query processing
- Interactive mode helpers

Validates: Requirements 1.1, 1.2, 1.3
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from io import StringIO
import sys

# Import CLI functions
import cli
from src.medical_explainer import MedicalExplainer
from src.exceptions import ValidationError, AnalysisError, ModelError, GenerationError


class TestCLIFunctions:
    """Test CLI helper functions."""
    
    def test_print_banner(self, capsys):
        """Test that banner prints correctly."""
        cli.print_banner()
        captured = capsys.readouterr()
        assert "Medical TinyLM Explainer" in captured.out
        assert "Command Line Interface" in captured.out
    
    def test_print_error(self, capsys):
        """Test error message formatting."""
        cli.print_error("Test Error", "This is a test error message")
        captured = capsys.readouterr()
        assert "✗ Test Error" in captured.out
        assert "This is a test error message" in captured.out
    
    def test_print_response(self, capsys):
        """Test response formatting."""
        cli.print_response("test query", "test response")
        captured = capsys.readouterr()
        assert "Query: test query" in captured.out
        assert "Response:" in captured.out
        assert "test response" in captured.out


class TestInitializeExplainer:
    """Test explainer initialization."""
    
    @patch('cli.MedicalExplainer')
    def test_successful_initialization(self, mock_explainer_class, capsys):
        """Test successful explainer initialization."""
        mock_instance = Mock()
        mock_explainer_class.return_value = mock_instance
        
        result = cli.initialize_explainer("test-model", "cpu")
        
        assert result == mock_instance
        mock_explainer_class.assert_called_once_with(
            model_path="test-model",
            device="cpu"
        )
        captured = capsys.readouterr()
        assert "initialized successfully" in captured.out
    
    @patch('cli.MedicalExplainer')
    def test_initialization_model_error(self, mock_explainer_class, capsys):
        """Test initialization with model error."""
        mock_explainer_class.side_effect = ModelError("Model not found")
        
        result = cli.initialize_explainer("invalid-model", "cpu")
        
        assert result is None
        captured = capsys.readouterr()
        assert "Model Error" in captured.out
        assert "Model not found" in captured.out
    
    @patch('cli.MedicalExplainer')
    def test_initialization_unexpected_error(self, mock_explainer_class, capsys):
        """Test initialization with unexpected error."""
        mock_explainer_class.side_effect = Exception("Unexpected error")
        
        result = cli.initialize_explainer("test-model", "cpu")
        
        assert result is None
        captured = capsys.readouterr()
        assert "Initialization Error" in captured.out


class TestProcessQuery:
    """Test query processing."""
    
    def test_successful_query(self, capsys):
        """Test successful query processing."""
        mock_explainer = Mock()
        mock_explainer.explain.return_value = "This is a test response"
        
        result = cli.process_query(mock_explainer, "test query")
        
        assert result is True
        mock_explainer.explain.assert_called_once_with("test query")
        captured = capsys.readouterr()
        assert "Query: test query" in captured.out
        assert "This is a test response" in captured.out
    
    def test_validation_error(self, capsys):
        """Test query with validation error."""
        mock_explainer = Mock()
        mock_explainer.explain.side_effect = ValidationError("Invalid input")
        
        result = cli.process_query(mock_explainer, "")
        
        assert result is False
        captured = capsys.readouterr()
        assert "Validation Error" in captured.out
        assert "Invalid input" in captured.out
    
    def test_analysis_error(self, capsys):
        """Test query with analysis error."""
        mock_explainer = Mock()
        mock_explainer.explain.side_effect = AnalysisError("Cannot analyze")
        
        result = cli.process_query(mock_explainer, "test")
        
        assert result is False
        captured = capsys.readouterr()
        assert "Analysis Error" in captured.out
    
    def test_generation_error(self, capsys):
        """Test query with generation error."""
        mock_explainer = Mock()
        mock_explainer.explain.side_effect = GenerationError("Generation failed")
        
        result = cli.process_query(mock_explainer, "test")
        
        assert result is False
        captured = capsys.readouterr()
        assert "Generation Error" in captured.out
    
    def test_unexpected_error(self, capsys):
        """Test query with unexpected error."""
        mock_explainer = Mock()
        mock_explainer.explain.side_effect = Exception("Unexpected")
        
        result = cli.process_query(mock_explainer, "test")
        
        assert result is False
        captured = capsys.readouterr()
        assert "Unexpected Error" in captured.out


class TestSingleQueryMode:
    """Test single query mode."""
    
    def test_successful_single_query(self):
        """Test successful single query execution."""
        mock_explainer = Mock()
        mock_explainer.explain.return_value = "Test response"
        
        exit_code = cli.single_query_mode(mock_explainer, "test query")
        
        assert exit_code == 0
        mock_explainer.explain.assert_called_once_with("test query")
    
    def test_failed_single_query(self):
        """Test failed single query execution."""
        mock_explainer = Mock()
        mock_explainer.explain.side_effect = ValidationError("Invalid")
        
        exit_code = cli.single_query_mode(mock_explainer, "")
        
        assert exit_code == 1


class TestInteractiveMode:
    """Test interactive mode."""
    
    @patch('builtins.input')
    def test_quit_command(self, mock_input, capsys):
        """Test quitting interactive mode."""
        mock_input.side_effect = ['quit']
        mock_explainer = Mock()
        
        cli.interactive_mode(mock_explainer)
        
        captured = capsys.readouterr()
        assert "Goodbye" in captured.out
    
    @patch('builtins.input')
    def test_help_command(self, mock_input, capsys):
        """Test help command in interactive mode."""
        mock_input.side_effect = ['help', 'quit']
        mock_explainer = Mock()
        
        cli.interactive_mode(mock_explainer)
        
        captured = capsys.readouterr()
        assert "Usage:" in captured.out
        assert "Example queries:" in captured.out
    
    @patch('builtins.input')
    def test_empty_input(self, mock_input, capsys):
        """Test empty input handling."""
        mock_input.side_effect = ['', 'quit']
        mock_explainer = Mock()
        
        cli.interactive_mode(mock_explainer)
        
        captured = capsys.readouterr()
        assert "Please enter a query" in captured.out
    
    @patch('builtins.input')
    def test_query_processing(self, mock_input, capsys):
        """Test query processing in interactive mode."""
        mock_input.side_effect = ['diabetes', 'quit']
        mock_explainer = Mock()
        mock_explainer.explain.return_value = "Diabetes is a chronic disease"
        
        cli.interactive_mode(mock_explainer)
        
        mock_explainer.explain.assert_called_once_with('diabetes')
        captured = capsys.readouterr()
        assert "Diabetes is a chronic disease" in captured.out
    
    @patch('builtins.input')
    def test_keyboard_interrupt(self, mock_input, capsys):
        """Test keyboard interrupt handling."""
        mock_input.side_effect = KeyboardInterrupt()
        mock_explainer = Mock()
        
        cli.interactive_mode(mock_explainer)
        
        captured = capsys.readouterr()
        assert "Goodbye" in captured.out


class TestMainFunction:
    """Test main function and argument parsing."""
    
    @patch('sys.argv', ['cli.py', '--help'])
    def test_help_argument(self):
        """Test --help argument."""
        with pytest.raises(SystemExit) as exc_info:
            cli.main()
        assert exc_info.value.code == 0
    
    @patch('sys.argv', ['cli.py', '--version'])
    def test_version_argument(self):
        """Test --version argument."""
        with pytest.raises(SystemExit) as exc_info:
            cli.main()
        assert exc_info.value.code == 0
    
    @patch('cli.initialize_explainer')
    @patch('cli.single_query_mode')
    @patch('sys.argv', ['cli.py', '--query', 'test query'])
    def test_single_query_argument(self, mock_single_mode, mock_init):
        """Test --query argument for single query mode."""
        mock_explainer = Mock()
        mock_init.return_value = mock_explainer
        mock_single_mode.return_value = 0
        
        with pytest.raises(SystemExit) as exc_info:
            cli.main()
        
        assert exc_info.value.code == 0
        mock_single_mode.assert_called_once_with(mock_explainer, 'test query')
    
    @patch('cli.initialize_explainer')
    @patch('cli.interactive_mode')
    @patch('sys.argv', ['cli.py'])
    def test_interactive_mode_default(self, mock_interactive, mock_init):
        """Test default interactive mode."""
        mock_explainer = Mock()
        mock_init.return_value = mock_explainer
        
        with pytest.raises(SystemExit) as exc_info:
            cli.main()
        
        assert exc_info.value.code == 0
        mock_interactive.assert_called_once_with(mock_explainer)
    
    @patch('cli.initialize_explainer')
    @patch('sys.argv', ['cli.py'])
    def test_initialization_failure(self, mock_init):
        """Test handling of initialization failure."""
        mock_init.return_value = None
        
        with pytest.raises(SystemExit) as exc_info:
            cli.main()
        
        assert exc_info.value.code == 1
    
    @patch('cli.initialize_explainer')
    @patch('sys.argv', ['cli.py', '--model', 'custom-model', '--device', 'cuda'])
    @patch('cli.interactive_mode')
    def test_custom_model_and_device(self, mock_interactive, mock_init):
        """Test custom model and device arguments."""
        mock_explainer = Mock()
        mock_init.return_value = mock_explainer
        
        with pytest.raises(SystemExit):
            cli.main()
        
        mock_init.assert_called_once_with('custom-model', 'cuda')


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
