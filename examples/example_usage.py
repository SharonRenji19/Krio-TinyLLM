"""
Example usage of the Medical TinyLM Explainer system.

This script demonstrates how to use the MedicalExplainer class to generate
medical explanations from user queries.

Note: This example requires a pre-trained TinyLM model to be available.
You can use models like:
- TinyLlama/TinyLlama-1.1B-Chat-v1.0
- microsoft/phi-2
- Qwen/Qwen-1_8B
"""

from src.medical_explainer import MedicalExplainer
from src.exceptions import ModelError


def main():
    """Main function demonstrating MedicalExplainer usage."""
    
    # Initialize the Medical Explainer
    # Note: Replace with an actual model path or HuggingFace model ID
    model_path = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    device = "cpu"  # Use "cuda" for GPU or "mps" for Apple Silicon
    
    print("Initializing Medical TinyLM Explainer...")
    print(f"Model: {model_path}")
    print(f"Device: {device}")
    print("-" * 60)
    
    try:
        explainer = MedicalExplainer(model_path=model_path, device=device)
        print("✓ Medical Explainer initialized successfully!\n")
    except ModelError as e:
        print(f"✗ Failed to initialize: {e}")
        print("\nNote: Make sure you have a valid model path.")
        print("You can download models from HuggingFace:")
        print("  - TinyLlama/TinyLlama-1.1B-Chat-v1.0")
        print("  - microsoft/phi-2")
        return
    
    # Example queries
    example_queries = [
        "diabetes",
        "what causes high blood pressure",
        "explain the symptoms of asthma",
        "I have been experiencing headaches and fatigue",
        "why do people get arthritis",
    ]
    
    print("Running example queries:")
    print("=" * 60)
    
    for i, query in enumerate(example_queries, 1):
        print(f"\n{i}. Query: \"{query}\"")
        print("-" * 60)
        
        # Generate explanation
        response = explainer.explain(query)
        
        print(f"Response:\n{response}")
        print("=" * 60)
    
    # Interactive mode
    print("\n\nInteractive Mode")
    print("=" * 60)
    print("Enter your medical queries (or 'quit' to exit):\n")
    
    while True:
        try:
            user_input = input("Query: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break
            
            if not user_input:
                print("Please enter a query.\n")
                continue
            
            print("-" * 60)
            response = explainer.explain(user_input)
            print(f"Response:\n{response}")
            print("=" * 60)
            print()
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nUnexpected error: {e}\n")


if __name__ == "__main__":
    main()
