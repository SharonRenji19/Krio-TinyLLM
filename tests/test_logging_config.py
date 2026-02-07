"""
Unit tests for logging configuration

These tests verify that the logging system is properly configured
and can be used throughout the application.
"""

import logging
import tempfile
from pathlib import Path

import pytest

from src.logging_config import setup_logging, get_logger


class TestLoggingConfiguration:
    """Test suite for logging configuration"""
    
    def test_setup_logging_default(self):
        """Test that setup_logging creates a logger with default settings"""
        logger = setup_logging()
        
        assert logger is not None
        assert logger.name == "medical_explainer"
        assert logger.level == logging.INFO
    
    def test_setup_logging_custom_level(self):
        """Test that setup_logging respects custom log level"""
        logger = setup_logging(log_level="DEBUG")
        
        assert logger.level == logging.DEBUG
    
    def test_setup_logging_with_file(self):
        """Test that setup_logging can write to a file"""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = Path(tmpdir) / "test.log"
            logger = setup_logging(log_file=str(log_file))
            
            # Log a test message
            logger.info("Test message")
            
            # Close all handlers to release file locks
            for handler in logger.handlers[:]:
                handler.close()
                logger.removeHandler(handler)
            
            # Verify file was created and contains the message
            assert log_file.exists()
            content = log_file.read_text()
            assert "Test message" in content
    
    def test_setup_logging_console_only(self):
        """Test that setup_logging can log to console only"""
        logger = setup_logging(log_to_console=True, log_file=None)
        
        # Should have at least one handler (console)
        assert len(logger.handlers) >= 1
    
    def test_get_logger(self):
        """Test that get_logger returns a properly named logger"""
        logger = get_logger("test_module")
        
        assert logger is not None
        assert "medical_explainer.test_module" in logger.name
    
    def test_logging_levels(self):
        """Test that different log levels work correctly"""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = Path(tmpdir) / "test.log"
            
            # Set up logger with WARNING level
            logger = setup_logging(log_level="WARNING", log_file=str(log_file))
            
            # Log messages at different levels
            logger.debug("Debug message")
            logger.info("Info message")
            logger.warning("Warning message")
            logger.error("Error message")
            
            # Close all handlers to release file locks
            for handler in logger.handlers[:]:
                handler.close()
                logger.removeHandler(handler)
            
            # Read log file
            content = log_file.read_text()
            
            # Only WARNING and ERROR should be logged
            assert "Debug message" not in content
            assert "Info message" not in content
            assert "Warning message" in content
            assert "Error message" in content
