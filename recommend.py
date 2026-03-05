"""
Interactive Carbon-Aware Training Recommendation CLI

Usage:
    python recommend.py                    # Interactive mode
    python recommend.py --model ResNet-34 --accuracy 90
    python recommend.py --list-models      # Show available models

Author: Carbon-Aware AI Research
"""

import argparse
import sys
from recommendation_model import CarbonRecommendationModel, print_recommendation


def interactive_mode(model):
    """Run interactive recommendation mode."""
    print("\n" + "="*60)
    print("  🌿 CARBON-AWARE TRAINING RECOMMENDER (Interactive)")
    print("="*60)
    print("\n  Available models:", list(model.label_encoders['model_name'].classes_))
    print("\n  Commands:")
    print("    • Enter model and accuracy (e.g., 'ResNet-34 90')")
    print("    • 'list' - Show available models")
    print("    • 'insights <model>' - Show model insights")
    print("    • 'quit' or 'exit' - Exit")
    
    while True:
        try:
            user_input = input("\n🔍 Enter [model] [target_accuracy]: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye! 👋")
            break
            
        if not user_input:
            continue
            
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Bye! 👋")
            break
            
        if user_input.lower() == 'list':
            print("\n  Available models:")
            for m in model.label_encoders['model_name'].classes_:
                insights = model.get_model_insights(m)
                if insights:
                    print(f"    • {m}: {insights['num_runs']} runs, "
                          f"{insights['accuracy_range']['min']}-{insights['accuracy_range']['max']}% accuracy")
            continue
            
        if user_input.lower().startswith('insights'):
            parts = user_input.split(maxsplit=1)
            if len(parts) == 2:
                model_name = parts[1].strip()
                insights = model.get_model_insights(model_name)
                if insights:
                    print(f"\n  📊 {model_name} Insights:")
                    print(f"     • Runs: {insights['num_runs']}")
                    print(f"     • Accuracy: {insights['accuracy_range']['min']}% - {insights['accuracy_range']['max']}%")
                    print(f"     • Carbon: {insights['carbon_range']['min']}g - {insights['carbon_range']['max']}g")
                    for target, key in [(90, 'for_90_accuracy'), (85, 'for_85_accuracy'), (80, 'for_80_accuracy')]:
                        if insights['optimal_epoch_range'][key]:
                            data = insights['optimal_epoch_range'][key]
                            print(f"     • For ≥{target}%: ~{data['avg_epochs']} epochs, ~{data['avg_carbon']}g CO₂")
                else:
                    print(f"  ⚠️  Model '{model_name}' not found")
            else:
                print("  Usage: insights <model_name>")
            continue
        
        # Parse model and accuracy
        parts = user_input.rsplit(maxsplit=1)
        if len(parts) != 2:
            print("  ⚠️  Usage: <model_name> <target_accuracy>")
            print("     Example: ResNet-34 90")
            continue
            
        model_name, acc_str = parts
        
        try:
            target_acc = float(acc_str)
        except ValueError:
            print(f"  ⚠️  Invalid accuracy value: {acc_str}")
            continue
        
        try:
            rec = model.get_optimal_config(model_name, target_acc)
            alternatives = model.get_all_recommendations(model_name, target_acc)
            print_recommendation(rec, alternatives)
        except ValueError as e:
            print(f"  ⚠️  {e}")
        except Exception as e:
            print(f"  ❌ Error: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Carbon-Aware Training Recommendation System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python recommend.py                          # Interactive mode
  python recommend.py --model ResNet-34 -a 90  # Get recommendation
  python recommend.py --list-models            # List available models
  python recommend.py --model ResNet-18 -a 85 --max-carbon 20
        """
    )
    
    parser.add_argument('--model', '-m', type=str, help='Model architecture name')
    parser.add_argument('--accuracy', '-a', type=float, help='Target accuracy percentage')
    parser.add_argument('--max-carbon', '-c', type=float, help='Maximum acceptable carbon (gCO₂)')
    parser.add_argument('--list-models', action='store_true', help='List available models')
    parser.add_argument('--top', '-n', type=int, default=5, help='Number of alternative configs to show')
    parser.add_argument('--train', action='store_true', help='Retrain the model on latest data')
    
    args = parser.parse_args()
    
    # Initialize model
    rec_model = CarbonRecommendationModel()
    rec_model.load_data()
    rec_model.prepare_features()
    
    if args.train:
        print("\n🔄 Retraining model on latest data...")
        rec_model.train_models()
        rec_model.save_model()
    else:
        try:
            rec_model.load_model()
        except FileNotFoundError:
            print("\n⚠️  No saved model found. Training new model...")
            rec_model.train_models()
            rec_model.save_model()
    
    # List models
    if args.list_models:
        print("\n📋 Available Models:")
        for m in rec_model.label_encoders['model_name'].classes_:
            insights = rec_model.get_model_insights(m)
            if insights:
                print(f"\n  {m}:")
                print(f"    • Training runs: {insights['num_runs']}")
                print(f"    • Accuracy: {insights['accuracy_range']['min']}% - {insights['accuracy_range']['max']}%")
                print(f"    • Carbon: {insights['carbon_range']['min']}g - {insights['carbon_range']['max']}g")
        return
    
    # Get recommendation
    if args.model and args.accuracy:
        try:
            rec = rec_model.get_optimal_config(args.model, args.accuracy, args.max_carbon)
            alternatives = rec_model.get_all_recommendations(args.model, args.accuracy, args.top)
            print_recommendation(rec, alternatives)
        except ValueError as e:
            print(f"\n❌ Error: {e}")
            sys.exit(1)
        return
    
    # Interactive mode
    interactive_mode(rec_model)


if __name__ == "__main__":
    main()
