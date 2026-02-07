#!/usr/bin/env python3
"""
Command-line interface for the Medical TinyLM Explainer.

This CLI provides a simple interface for users to interact with the Medical
TinyLM Explainer system. It supports both single-query mode and interactive mode.

Usage:
    # Interactive mode (default)
    python cli.py

    # Single query mode
    python cli.py --query "what causes diabetes"

    # Specify model and device
    python cli.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --device cuda

    # Show help
    python cli.py --help
"""

import argparse
import sys
from typing import Optional

from src.medical_explainer import MedicalExplainer
from src.exceptions import ValidationError, AnalysisError, ModelError, GenerationError


def print_banner():
    """Print welcome banner."""
    print("=" * 70)
    print("  Medical TinyLM Explainer - Command Line Interface")
    print("=" * 70)
    print()


def print_error(error_type: str, message: str):
    """Print formatted error message."""
    print(f"\n✗ {error_type}: {message}\n")


def print_response(query: str, response: str):
    """Print formatted response."""
    print(f"\nQuery: {query}")
    print("-" * 70)
    print(f"Response:\n{response}")
    print("-" * 70)
    print()


def initialize_explainer(model_path: str, device: str) -> Optional[MedicalExplainer]:
    """
    Initialize the Medical Explainer.
    
    Args:
        model_path: Path to the TinyLM model
        device: Device to run on (cpu, cuda, mps)
        
    Returns:
        MedicalExplainer instance or None if initialization fails
    """
    print(f"Initializing Medical TinyLM Explainer...")
    print(f"  Model: {model_path}")
    print(f"  Device: {device}")
    print()
    
    try:
        explainer = MedicalExplainer(model_path=model_path, device=device)
        print("✓ Medical Explainer initialized successfully!\n")
        return explainer
    except ModelError as e:
        print_error("Model Error", str(e))
        print("Note: Make sure you have a valid model path.")
        print("You can download models from HuggingFace:")
        print("  - TinyLlama/TinyLlama-1.1B-Chat-v1.0")
        print("  - microsoft/phi-2")
        print("  - Qwen/Qwen-1_8B")
        return None
    except Exception as e:
        print_error("Initialization Error", str(e))
        return None


def process_query(explainer: MedicalExplainer, query: str) -> bool:
    """
    Process a single query and display the response.
    
    Args:
        explainer: MedicalExplainer instance
        query: User query string
        
    Returns:
        True if successful, False if error occurred
    """
    try:
        response = explainer.explain(query)
        print_response(query, response)
        return True
    except ValidationError as e:
        print_error("Validation Error", str(e))
        return False
    except AnalysisError as e:
        print_error("Analysis Error", str(e))
        return False
    except GenerationError as e:
        print_error("Generation Error", str(e))
        return False
    except Exception as e:
        print_error("Unexpected Error", str(e))
        return False


def interactive_mode(explainer: MedicalExplainer):
    """
    Run the CLI in interactive mode.
    
    Args:
        explainer: MedicalExplainer instance
    """
    print("Interactive Mode")
    print("=" * 70)
    print("Enter your medical queries (or 'quit' to exit)")
    print("Commands: 'quit', 'exit', 'q' - Exit the program")
    print("          'help' - Show usage information")
    print("=" * 70)
    print()
    
    while True:
        try:
            # Get user input
            user_input = input("Query: ").strip()
            
            # Handle empty input
            if not user_input:
                print("Please enter a query.\n")
                continue
            
            # Handle commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\nThank you for using Medical TinyLM Explainer. Goodbye!")
                break
            
            if user_input.lower() == 'help':
                print("\nUsage:")
                print("  - Enter any medical query to get an explanation")
                print("  - Type 'quit', 'exit', or 'q' to exit")
                print("  - Type 'help' to see this message")
                print("\nExample queries:")
                print("  - diabetes")
                print("  - what causes high blood pressure")
                print("  - explain the symptoms of asthma")
                print()
                continue
            
            # Process the query
            process_query(explainer, user_input)
            
        except KeyboardInterrupt:
            print("\n\nThank you for using Medical TinyLM Explainer. Goodbye!")
            break
        except EOFError:
            print("\n\nThank you for using Medical TinyLM Explainer. Goodbye!")
            break


def single_query_mode(explainer: MedicalExplainer, query: str) -> int:
    """
    Process a single query and exit.
    
    Args:
        explainer: MedicalExplainer instance
        query: User query string
        
    Returns:
        Exit code (0 for success, 1 for error)
    """
    success = process_query(explainer, query)
    return 0 if success else 1


def main():
    """Main entry point for the CLI."""
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="Medical TinyLM Explainer - Generate medical explanations using a small language model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode
  python cli.py

  # Single query
  python cli.py --query "what causes diabetes"

  # Specify model and device
  python cli.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --device cuda

  # Use GPU acceleration
  python cli.py --device cuda --query "explain asthma symptoms"
        """
    )
    
    parser.add_argument(
        '--query', '-q',
        type=str,
        help='Single query to process (if not provided, enters interactive mode)'
    )
    
    parser.add_argument(
        '--model', '-m',
        type=str,
        default='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
        help='Path or HuggingFace ID of the TinyLM model (default: TinyLlama/TinyLlama-1.1B-Chat-v1.0)'
    )
    
    parser.add_argument(
        '--device', '-d',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda', 'mps'],
        help='Device to run the model on (default: cpu)'
    )
    
    parser.add_argument(
        '--version', '-v',
        action='version',
        version='Medical TinyLM Explainer v1.0.0'
    )
    
    args = parser.parse_args()
    
    # Print banner
    print_banner()
    
    # Initialize the explainer
    explainer = initialize_explainer(args.model, args.device)
    if explainer is None:
        sys.exit(1)
    
    # Run in appropriate mode
    if args.query:
        # Single query mode
        exit_code = single_query_mode(explainer, args.query)
        sys.exit(exit_code)
    else:
        # Interactive mode
        interactive_mode(explainer)
        sys.exit(0)


if __name__ == "__main__":
    main()
