"""
Learning Curve Extrapolation & Synthetic Data Generation

This script analyzes epoch-level training data to:
1. Fit learning curves for each model
2. Estimate asymptotic maximum accuracy
3. Predict epochs needed to reach target accuracy
4. Generate synthetic data for unseen configurations

Usage: python extrapolate_learning_curves.py
"""

import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import linregress
import warnings
warnings.filterwarnings('ignore')


def exponential_learning_curve(epoch, a_max, a_0, decay_rate):
    """
    Exponential learning curve model.
    accuracy = a_max - (a_max - a_0) * exp(-decay_rate * epoch)
    
    Parameters:
    - a_max: Asymptotic maximum accuracy
    - a_0: Initial accuracy at epoch 0
    - decay_rate: Learning speed (higher = faster learning)
    """
    return a_max - (a_max - a_0) * np.exp(-decay_rate * epoch)


def logarithmic_learning_curve(epoch, a, b):
    """
    Logarithmic learning curve: accuracy = a * log(epoch + 1) + b
    Simpler model that often works well.
    """
    return a * np.log(epoch + 1) + b


def analyze_model_learning_curve(df, model_name):
    """Analyze learning curve for a specific model."""
    
    model_data = df[df['model_name'] == model_name].copy()
    
    if len(model_data) == 0:
        return None
    
    # Group by epochs and get average accuracy
    epoch_accuracy = model_data.groupby('total_epochs')['final_accuracy'].agg(['mean', 'max', 'min', 'count']).reset_index()
    epoch_accuracy.columns = ['epochs', 'mean_acc', 'max_acc', 'min_acc', 'count']
    
    epochs = epoch_accuracy['epochs'].values
    accuracies = epoch_accuracy['max_acc'].values  # Use max to estimate potential
    
    results = {
        'model_name': model_name,
        'data_points': len(model_data),
        'epoch_range': (epochs.min(), epochs.max()),
        'accuracy_range': (accuracies.min(), accuracies.max()),
        'observed_max': accuracies.max(),
    }
    
    # Try to fit exponential curve
    try:
        # Initial guesses: max slightly above observed, start at 30%, decay of 0.1
        p0 = [accuracies.max() + 5, 30, 0.1]
        bounds = ([accuracies.max(), 0, 0.001], [100, 50, 1.0])
        
        popt, pcov = curve_fit(
            exponential_learning_curve, 
            epochs, 
            accuracies, 
            p0=p0,
            bounds=bounds,
            maxfev=5000
        )
        
        a_max, a_0, decay_rate = popt
        
        # Predict accuracy at various epochs
        predicted_epochs = np.arange(1, 101)
        predicted_acc = exponential_learning_curve(predicted_epochs, a_max, a_0, decay_rate)
        
        results['fit_success'] = True
        results['asymptotic_max'] = round(a_max, 2)
        results['initial_accuracy'] = round(a_0, 2)
        results['decay_rate'] = round(decay_rate, 4)
        results['predicted_curve'] = list(zip(predicted_epochs.tolist(), predicted_acc.tolist()))
        
        # Estimate epochs needed for target accuracies
        targets = [80, 85, 90, 95]
        for target in targets:
            if target <= a_max:
                # Solve: target = a_max - (a_max - a_0) * exp(-decay_rate * e)
                # e = -ln((a_max - target) / (a_max - a_0)) / decay_rate
                ratio = (a_max - target) / (a_max - a_0)
                if ratio > 0:
                    epochs_needed = -np.log(ratio) / decay_rate
                    results[f'epochs_for_{target}%'] = round(epochs_needed, 1)
                else:
                    results[f'epochs_for_{target}%'] = "Already exceeded"
            else:
                results[f'epochs_for_{target}%'] = f"Impossible (max ≈ {a_max:.1f}%)"
                
    except Exception as e:
        results['fit_success'] = False
        results['fit_error'] = str(e)
        
        # Fallback: simple linear extrapolation
        slope, intercept, _, _, _ = linregress(epochs, accuracies)
        results['linear_slope'] = round(slope, 3)
        results['asymptotic_max'] = "Unknown (fit failed)"
    
    return results


def predict_epochs_for_accuracy(model_results, target_accuracy):
    """Predict how many epochs needed for target accuracy."""
    
    if not model_results.get('fit_success', False):
        return None
        
    a_max = model_results['asymptotic_max']
    a_0 = model_results['initial_accuracy']
    decay_rate = model_results['decay_rate']
    
    if target_accuracy >= a_max:
        return {
            'achievable': False,
            'reason': f"Target {target_accuracy}% exceeds model's asymptotic maximum ({a_max:.1f}%)",
            'suggested_max': a_max
        }
    
    # Calculate epochs needed
    ratio = (a_max - target_accuracy) / (a_max - a_0)
    if ratio <= 0:
        return {'achievable': True, 'epochs_needed': 1, 'confidence': 'high'}
        
    epochs_needed = -np.log(ratio) / decay_rate
    
    # Estimate confidence based on extrapolation distance
    observed_max_epochs = model_results['epoch_range'][1]
    if epochs_needed <= observed_max_epochs:
        confidence = 'high'
    elif epochs_needed <= observed_max_epochs * 1.5:
        confidence = 'medium'
    else:
        confidence = 'low (extrapolating beyond observed data)'
    
    return {
        'achievable': True,
        'epochs_needed': round(epochs_needed, 1),
        'confidence': confidence,
        'predicted_accuracy': target_accuracy,
        'asymptotic_max': a_max
    }


def generate_synthetic_predictions(model_results, model_name):
    """Generate synthetic data points for unseen configurations."""
    
    if not model_results.get('fit_success', False):
        return []
    
    a_max = model_results['asymptotic_max']
    a_0 = model_results['initial_accuracy']
    decay_rate = model_results['decay_rate']
    
    synthetic_data = []
    
    # Generate predictions for various epoch counts
    for epochs in [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]:
        for batch_size in [64, 128]:
            for precision in ['FP16', 'FP32']:
                for lr in [0.01, 0.001]:
                    
                    # Base accuracy from learning curve
                    base_acc = exponential_learning_curve(epochs, a_max, a_0, decay_rate)
                    
                    # Adjust for precision (FP16 slightly faster convergence)
                    if precision == 'FP16':
                        acc_adjustment = 0.2  # Slight boost due to regularization effect
                        energy_factor = 0.65  # 35% energy savings
                    else:
                        acc_adjustment = 0
                        energy_factor = 1.0
                    
                    # Adjust for learning rate
                    if lr == 0.01:
                        lr_adjustment = 1.0  # Faster initial learning
                    else:
                        lr_adjustment = 0.95  # Slower but potentially more stable
                    
                    # Adjust for batch size (128 often better for efficiency)
                    if batch_size == 128:
                        batch_adjustment = 1.0
                        time_factor = 0.85
                    else:
                        batch_adjustment = 0.98
                        time_factor = 1.0
                    
                    predicted_acc = min(base_acc * lr_adjustment + acc_adjustment, a_max)
                    
                    # Estimate energy (rough model based on observed data)
                    base_energy_per_epoch = {
                        'MobileNet-V2': 0.00045,
                        'Simple-CNN': 0.00033,
                        'ResNet-18': 0.00135,
                        'ResNet-34': 0.00140
                    }.get(model_name, 0.001)
                    
                    predicted_energy = epochs * base_energy_per_epoch * energy_factor * time_factor
                    predicted_carbon = predicted_energy * 920  # Tamil Nadu grid
                    
                    synthetic_data.append({
                        'model_name': model_name,
                        'epochs': epochs,
                        'batch_size': batch_size,
                        'learning_rate': lr,
                        'precision': precision,
                        'predicted_accuracy': round(predicted_acc, 2),
                        'predicted_energy_kwh': round(predicted_energy, 6),
                        'predicted_carbon_grams': round(predicted_carbon, 2),
                        'data_type': 'synthetic',
                        'confidence': 'medium' if epochs <= 50 else 'low'
                    })
    
    return synthetic_data


def main():
    print("\n" + "="*70)
    print("  📈 LEARNING CURVE ANALYSIS & EXTRAPOLATION")
    print("="*70)
    
    # Load training data
    df = pd.read_csv('./data/training_data.csv')
    print(f"\n📊 Loaded {len(df)} training runs")
    
    models = df['model_name'].unique()
    all_results = {}
    all_synthetic = []
    
    for model in models:
        print(f"\n{'─'*50}")
        print(f"  Analyzing: {model}")
        print(f"{'─'*50}")
        
        results = analyze_model_learning_curve(df, model)
        all_results[model] = results
        
        if results:
            print(f"  📁 Data points: {results['data_points']}")
            print(f"  📊 Epoch range: {results['epoch_range'][0]} - {results['epoch_range'][1]}")
            print(f"  🎯 Observed max accuracy: {results['observed_max']:.2f}%")
            
            if results.get('fit_success'):
                print(f"\n  ✅ Learning Curve Fit Successful!")
                print(f"     • Asymptotic Maximum: {results['asymptotic_max']:.2f}%")
                print(f"     • Initial Accuracy: {results['initial_accuracy']:.2f}%")
                print(f"     • Learning Rate (decay): {results['decay_rate']:.4f}")
                
                print(f"\n  📈 Epochs Needed for Target Accuracy:")
                for target in [80, 85, 90, 95]:
                    key = f'epochs_for_{target}%'
                    if key in results:
                        print(f"     • {target}%: {results[key]}")
                
                # Generate synthetic predictions
                synthetic = generate_synthetic_predictions(results, model)
                all_synthetic.extend(synthetic)
                print(f"\n  🧪 Generated {len(synthetic)} synthetic predictions")
            else:
                print(f"\n  ⚠️  Curve fitting failed: {results.get('fit_error', 'Unknown')}")
    
    # Save synthetic data
    if all_synthetic:
        synthetic_df = pd.DataFrame(all_synthetic)
        synthetic_path = './data/synthetic_predictions.csv'
        synthetic_df.to_csv(synthetic_path, index=False)
        print(f"\n\n💾 Saved {len(all_synthetic)} synthetic predictions to: {synthetic_path}")
    
    # Summary table
    print("\n\n" + "="*70)
    print("  📊 SUMMARY: ASYMPTOTIC MAXIMUM ACCURACY BY MODEL")
    print("="*70)
    print(f"\n  {'Model':<15} {'Observed Max':>12} {'Predicted Max':>13} {'Reachable?':>12}")
    print(f"  {'-'*15} {'-'*12} {'-'*13} {'-'*12}")
    
    for model, results in all_results.items():
        if results and results.get('fit_success'):
            observed = f"{results['observed_max']:.1f}%"
            predicted = f"{results['asymptotic_max']:.1f}%"
            reachable_90 = "Yes" if results['asymptotic_max'] >= 90 else "No"
            print(f"  {model:<15} {observed:>12} {predicted:>13} {reachable_90:>12}")
    
    print("\n" + "="*70)
    print("  ✅ Analysis Complete!")
    print("="*70 + "\n")
    
    return all_results, all_synthetic


if __name__ == "__main__":
    results, synthetic = main()
