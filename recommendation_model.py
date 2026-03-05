"""
Carbon-Aware Training Recommendation System

This module trains a machine learning model on your collected training data
and provides recommendations for optimal training configurations to achieve
a target accuracy with minimum carbon emissions.

Usage:
    python recommendation_model.py

Author: Carbon-Aware AI Research
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import pickle
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class CarbonRecommendationModel:
    """
    A recommendation system that predicts optimal training configurations
    to achieve target accuracy with minimum carbon emissions.
    """
    
    def __init__(self, data_path="./data/training_data.csv"):
        self.data_path = data_path
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.accuracy_model = None
        self.carbon_model = None
        self.epochs_model = None
        self.df = None
        self.feature_importance = {}
        
    def load_data(self):
        """Load and preprocess training data."""
        print("\n📊 Loading training data...")
        self.df = pd.read_csv(self.data_path)
        print(f"   ✓ Loaded {len(self.df)} training runs")
        print(f"   ✓ Models: {self.df['model_name'].unique().tolist()}")
        print(f"   ✓ Epoch range: {self.df['total_epochs'].min()} - {self.df['total_epochs'].max()}")
        print(f"   ✓ Accuracy range: {self.df['final_accuracy'].min():.1f}% - {self.df['final_accuracy'].max():.1f}%")
        return self
        
    def prepare_features(self):
        """Prepare features for model training."""
        print("\n🔧 Preparing features...")
        
        # Create a copy for processing
        df = self.df.copy()
        
        # Encode categorical features
        categorical_cols = ['model_name', 'precision']
        for col in categorical_cols:
            le = LabelEncoder()
            df[f'{col}_encoded'] = le.fit_transform(df[col])
            self.label_encoders[col] = le
        
        # Feature columns for prediction
        self.feature_cols = [
            'model_name_encoded', 
            'total_epochs', 
            'batch_size', 
            'learning_rate', 
            'precision_encoded'
        ]
        
        # Target columns
        self.X = df[self.feature_cols]
        self.y_accuracy = df['final_accuracy']
        self.y_carbon = df['total_carbon_grams']
        
        # Scale features
        self.X_scaled = self.scaler.fit_transform(self.X)
        
        print(f"   ✓ Features prepared: {len(self.feature_cols)} features")
        return self
        
    def train_models(self):
        """Train prediction models."""
        print("\n🧠 Training prediction models...")
        
        # Split data
        X_train, X_test, y_acc_train, y_acc_test = train_test_split(
            self.X_scaled, self.y_accuracy, test_size=0.2, random_state=42
        )
        _, _, y_carbon_train, y_carbon_test = train_test_split(
            self.X_scaled, self.y_carbon, test_size=0.2, random_state=42
        )
        
        # Train Accuracy Prediction Model
        print("\n   📈 Training Accuracy Model (Gradient Boosting)...")
        self.accuracy_model = GradientBoostingRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=42
        )
        self.accuracy_model.fit(X_train, y_acc_train)
        
        # Evaluate accuracy model
        acc_pred = self.accuracy_model.predict(X_test)
        acc_mae = mean_absolute_error(y_acc_test, acc_pred)
        acc_r2 = r2_score(y_acc_test, acc_pred)
        print(f"      ✓ MAE: {acc_mae:.2f}% | R²: {acc_r2:.3f}")
        
        # Train Carbon Prediction Model
        print("\n   🌿 Training Carbon Model (Random Forest)...")
        self.carbon_model = RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            random_state=42
        )
        self.carbon_model.fit(X_train, y_carbon_train)
        
        # Evaluate carbon model
        carbon_pred = self.carbon_model.predict(X_test)
        carbon_mae = mean_absolute_error(y_carbon_test, carbon_pred)
        carbon_r2 = r2_score(y_carbon_test, carbon_pred)
        print(f"      ✓ MAE: {carbon_mae:.2f} gCO₂ | R²: {carbon_r2:.3f}")
        
        # Store feature importance
        self.feature_importance['accuracy'] = dict(zip(
            self.feature_cols, 
            self.accuracy_model.feature_importances_
        ))
        self.feature_importance['carbon'] = dict(zip(
            self.feature_cols, 
            self.carbon_model.feature_importances_
        ))
        
        # Cross-validation scores
        print("\n   🔄 Cross-validation (5-fold)...")
        acc_cv = cross_val_score(self.accuracy_model, self.X_scaled, self.y_accuracy, cv=5)
        carbon_cv = cross_val_score(self.carbon_model, self.X_scaled, self.y_carbon, cv=5)
        print(f"      Accuracy Model CV R²: {acc_cv.mean():.3f} ± {acc_cv.std():.3f}")
        print(f"      Carbon Model CV R²: {carbon_cv.mean():.3f} ± {carbon_cv.std():.3f}")
        
        self.metrics = {
            'accuracy_mae': acc_mae,
            'accuracy_r2': acc_r2,
            'carbon_mae': carbon_mae,
            'carbon_r2': carbon_r2,
            'accuracy_cv': acc_cv.tolist(),
            'carbon_cv': carbon_cv.tolist()
        }
        
        return self
        
    def get_optimal_config(self, model_name, target_accuracy, max_carbon=None):
        """
        Find the optimal configuration to achieve target accuracy
        with minimum carbon emissions.
        
        Args:
            model_name: Model architecture (e.g., "ResNet-34", "ResNet-18")
            target_accuracy: Target accuracy percentage (e.g., 90)
            max_carbon: Maximum acceptable carbon emissions in gCO₂ (optional)
            
        Returns:
            dict: Optimal configuration with predicted outcomes
        """
        # Validate model name
        available_models = self.label_encoders['model_name'].classes_
        if model_name not in available_models:
            raise ValueError(f"Model '{model_name}' not found. Available: {list(available_models)}")
        
        model_encoded = self.label_encoders['model_name'].transform([model_name])[0]
        
        # Grid search over parameter space
        param_grid = {
            'epochs': list(range(5, 55, 3)),  # 5 to 54 epochs
            'batch_size': [64, 128],
            'learning_rate': [0.01, 0.001],
            'precision': ['FP32', 'FP16']
        }
        
        best_config = None
        min_carbon = float('inf')
        best_accuracy_diff = float('inf')
        
        candidates = []
        
        for epochs in param_grid['epochs']:
            for batch in param_grid['batch_size']:
                for lr in param_grid['learning_rate']:
                    for precision in param_grid['precision']:
                        precision_encoded = self.label_encoders['precision'].transform([precision])[0]
                        
                        # Create feature vector
                        features = [[model_encoded, epochs, batch, lr, precision_encoded]]
                        features_scaled = self.scaler.transform(features)
                        
                        # Predict accuracy and carbon
                        pred_accuracy = self.accuracy_model.predict(features_scaled)[0]
                        pred_carbon = self.carbon_model.predict(features_scaled)[0]
                        
                        # Check if meets accuracy target
                        accuracy_diff = abs(pred_accuracy - target_accuracy)
                        meets_target = pred_accuracy >= target_accuracy - 1  # Within 1% tolerance
                        
                        # Check carbon constraint
                        if max_carbon and pred_carbon > max_carbon:
                            continue
                        
                        candidates.append({
                            'epochs': int(epochs),
                            'batch_size': int(batch),
                            'learning_rate': float(lr),
                            'precision': precision,
                            'predicted_accuracy': float(round(pred_accuracy, 2)),
                            'predicted_carbon_grams': float(round(pred_carbon, 2)),
                            'accuracy_diff': float(accuracy_diff),
                            'meets_target': bool(meets_target)
                        })
        
        # Sort candidates: prioritize meeting target, then minimize carbon
        candidates_meeting_target = [c for c in candidates if c['meets_target']]
        
        if candidates_meeting_target:
            # Among configs meeting target, find lowest carbon
            best = min(candidates_meeting_target, key=lambda x: x['predicted_carbon_grams'])
        else:
            # No config meets target, find closest to target with lowest carbon
            candidates.sort(key=lambda x: (x['accuracy_diff'], x['predicted_carbon_grams']))
            best = candidates[0] if candidates else None
        
        if best:
            # Add additional insights
            best['model_name'] = model_name
            best['target_accuracy'] = float(target_accuracy)
            best['carbon_efficiency'] = float(round(best['predicted_accuracy'] / best['predicted_carbon_grams'], 3))
            
            # Compare to historical data
            model_data = self.df[self.df['model_name'] == model_name]
            if len(model_data) > 0:
                similar = model_data[model_data['final_accuracy'] >= target_accuracy - 2]
                if len(similar) > 0:
                    best['historical_min_carbon'] = float(round(similar['total_carbon_grams'].min(), 2))
                    best['historical_avg_carbon'] = float(round(similar['total_carbon_grams'].mean(), 2))
                    best['carbon_savings_vs_avg'] = float(round(
                        (best['historical_avg_carbon'] - best['predicted_carbon_grams']) 
                        / best['historical_avg_carbon'] * 100, 1
                    ))
        
        return best
    
    def get_all_recommendations(self, model_name, target_accuracy, top_n=5):
        """Get top N recommendations sorted by carbon efficiency."""
        model_encoded = self.label_encoders['model_name'].transform([model_name])[0]
        
        param_grid = {
            'epochs': list(range(5, 55, 2)),
            'batch_size': [64, 128],
            'learning_rate': [0.01, 0.001],
            'precision': ['FP32', 'FP16']
        }
        
        candidates = []
        
        for epochs in param_grid['epochs']:
            for batch in param_grid['batch_size']:
                for lr in param_grid['learning_rate']:
                    for precision in param_grid['precision']:
                        precision_encoded = self.label_encoders['precision'].transform([precision])[0]
                        
                        features = [[model_encoded, epochs, batch, lr, precision_encoded]]
                        features_scaled = self.scaler.transform(features)
                        
                        pred_accuracy = self.accuracy_model.predict(features_scaled)[0]
                        pred_carbon = self.carbon_model.predict(features_scaled)[0]
                        
                        if pred_accuracy >= target_accuracy - 2:  # Within 2% of target
                            candidates.append({
                                'epochs': int(epochs),
                                'batch_size': int(batch),
                                'learning_rate': float(lr),
                                'precision': precision,
                                'predicted_accuracy': float(round(pred_accuracy, 2)),
                                'predicted_carbon_grams': float(round(pred_carbon, 2)),
                                'efficiency': float(round(pred_accuracy / pred_carbon, 3))
                            })
        
        # Sort by carbon (lowest first) among those that meet accuracy target
        candidates.sort(key=lambda x: x['predicted_carbon_grams'])
        return candidates[:top_n]
    
    def get_model_insights(self, model_name):
        """Get insights for a specific model based on historical data."""
        model_data = self.df[self.df['model_name'] == model_name]
        
        if len(model_data) == 0:
            return None
            
        insights = {
            'model_name': model_name,
            'num_runs': len(model_data),
            'accuracy_range': {
                'min': round(model_data['final_accuracy'].min(), 2),
                'max': round(model_data['final_accuracy'].max(), 2),
                'mean': round(model_data['final_accuracy'].mean(), 2)
            },
            'carbon_range': {
                'min': round(model_data['total_carbon_grams'].min(), 2),
                'max': round(model_data['total_carbon_grams'].max(), 2),
                'mean': round(model_data['total_carbon_grams'].mean(), 2)
            },
            'optimal_epoch_range': {
                'for_80_accuracy': None,
                'for_85_accuracy': None,
                'for_90_accuracy': None
            },
            'best_config': None
        }
        
        # Find best accuracy/carbon ratio config
        model_data_sorted = model_data.sort_values('accuracy_per_energy', ascending=False)
        if len(model_data_sorted) > 0:
            best = model_data_sorted.iloc[0]
            insights['best_config'] = {
                'epochs': int(best['total_epochs']),
                'batch_size': int(best['batch_size']),
                'learning_rate': best['learning_rate'],
                'precision': best['precision'],
                'accuracy': best['final_accuracy'],
                'carbon_grams': best['total_carbon_grams']
            }
        
        # Epoch recommendations for different accuracy targets
        for target, key in [(80, 'for_80_accuracy'), (85, 'for_85_accuracy'), (90, 'for_90_accuracy')]:
            subset = model_data[model_data['final_accuracy'] >= target]
            if len(subset) > 0:
                insights['optimal_epoch_range'][key] = {
                    'min_epochs': int(subset['total_epochs'].min()),
                    'avg_epochs': int(subset['total_epochs'].mean()),
                    'avg_carbon': round(subset['total_carbon_grams'].mean(), 2)
                }
        
        return insights
    
    def save_model(self, path="./data/recommendation_model.pkl"):
        """Save trained model to disk."""
        model_data = {
            'accuracy_model': self.accuracy_model,
            'carbon_model': self.carbon_model,
            'label_encoders': self.label_encoders,
            'scaler': self.scaler,
            'feature_cols': self.feature_cols,
            'feature_importance': self.feature_importance,
            'metrics': self.metrics,
            'training_date': datetime.now().isoformat()
        }
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"\n💾 Model saved to: {path}")
        return self
    
    def load_model(self, path="./data/recommendation_model.pkl"):
        """Load trained model from disk."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model not found at {path}. Train first with train_models().")
        
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.accuracy_model = model_data['accuracy_model']
        self.carbon_model = model_data['carbon_model']
        self.label_encoders = model_data['label_encoders']
        self.scaler = model_data['scaler']
        self.feature_cols = model_data['feature_cols']
        self.feature_importance = model_data.get('feature_importance', {})
        self.metrics = model_data.get('metrics', {})
        
        print(f"\n📂 Model loaded from: {path}")
        print(f"   Trained on: {model_data.get('training_date', 'Unknown')}")
        return self


def print_recommendation(rec, show_alternatives=None):
    """Pretty print a recommendation."""
    print("\n" + "="*60)
    print("  🎯 OPTIMAL TRAINING CONFIGURATION")
    print("="*60)
    print(f"\n  Model: {rec['model_name']}")
    print(f"  Target Accuracy: {rec['target_accuracy']}%")
    print("\n  📋 RECOMMENDED PARAMETERS:")
    print(f"     • Epochs:        {rec['epochs']}")
    print(f"     • Batch Size:    {rec['batch_size']}")
    print(f"     • Learning Rate: {rec['learning_rate']}")
    print(f"     • Precision:     {rec['precision']}")
    print("\n  📊 PREDICTED OUTCOMES:")
    print(f"     • Accuracy:      {rec['predicted_accuracy']:.2f}%")
    print(f"     • Carbon:        {rec['predicted_carbon_grams']:.2f} gCO₂")
    print(f"     • Efficiency:    {rec['carbon_efficiency']:.3f} acc/gCO₂")
    
    if 'historical_avg_carbon' in rec:
        print("\n  📈 vs HISTORICAL DATA:")
        print(f"     • Avg Carbon (similar accuracy): {rec['historical_avg_carbon']:.2f} gCO₂")
        print(f"     • Min Carbon (similar accuracy): {rec['historical_min_carbon']:.2f} gCO₂")
        if rec['carbon_savings_vs_avg'] > 0:
            print(f"     • Estimated Savings: {rec['carbon_savings_vs_avg']:.1f}% less carbon ✨")
    
    if not rec['meets_target']:
        print("\n  ⚠️  NOTE: Target accuracy may not be achievable with this model.")
        print(f"      Maximum predicted accuracy: {rec['predicted_accuracy']:.2f}%")
    
    if show_alternatives:
        print("\n  🔄 ALTERNATIVE CONFIGURATIONS:")
        for i, alt in enumerate(show_alternatives[:3], 1):
            print(f"     {i}. Epochs={alt['epochs']}, BS={alt['batch_size']}, "
                  f"LR={alt['learning_rate']}, {alt['precision']} → "
                  f"{alt['predicted_accuracy']:.1f}% / {alt['predicted_carbon_grams']:.1f}g")
    
    print("\n" + "="*60)


def main():
    """Main training and demo."""
    print("\n" + "="*60)
    print("  🌿 CARBON-AWARE TRAINING RECOMMENDATION SYSTEM")
    print("="*60)
    
    # Initialize and train model
    model = CarbonRecommendationModel()
    model.load_data()
    model.prepare_features()
    model.train_models()
    model.save_model()
    
    # Display feature importance
    print("\n📊 FEATURE IMPORTANCE:")
    print("\n   For Accuracy Prediction:")
    for feat, imp in sorted(model.feature_importance['accuracy'].items(), 
                           key=lambda x: x[1], reverse=True):
        print(f"      {feat}: {imp:.3f}")
    
    print("\n   For Carbon Prediction:")
    for feat, imp in sorted(model.feature_importance['carbon'].items(), 
                           key=lambda x: x[1], reverse=True):
        print(f"      {feat}: {imp:.3f}")
    
    # Demo recommendations
    print("\n\n" + "="*60)
    print("  📋 DEMO: RECOMMENDATION EXAMPLES")
    print("="*60)
    
    # Example 1: ResNet-34 with 90% accuracy target
    print("\n\n🔍 Query: ResNet-34 targeting 90% accuracy")
    rec = model.get_optimal_config("ResNet-34", 90)
    alternatives = model.get_all_recommendations("ResNet-34", 90)
    print_recommendation(rec, alternatives)
    
    # Example 2: ResNet-18 with 85% accuracy target
    print("\n\n🔍 Query: ResNet-18 targeting 85% accuracy")
    rec = model.get_optimal_config("ResNet-18", 85)
    alternatives = model.get_all_recommendations("ResNet-18", 85)
    print_recommendation(rec, alternatives)
    
    # Example 3: Simple-CNN with 80% accuracy target  
    print("\n\n🔍 Query: Simple-CNN targeting 80% accuracy")
    rec = model.get_optimal_config("Simple-CNN", 80)
    alternatives = model.get_all_recommendations("Simple-CNN", 80)
    print_recommendation(rec, alternatives)
    
    # Model insights
    print("\n\n" + "="*60)
    print("  📊 MODEL INSIGHTS FROM HISTORICAL DATA")
    print("="*60)
    
    for model_name in ["ResNet-34", "ResNet-18", "Simple-CNN", "MobileNet-V2"]:
        insights = model.get_model_insights(model_name)
        if insights:
            print(f"\n  {model_name}:")
            print(f"     • Runs: {insights['num_runs']}")
            print(f"     • Accuracy: {insights['accuracy_range']['min']}% - {insights['accuracy_range']['max']}%")
            print(f"     • Carbon: {insights['carbon_range']['min']}g - {insights['carbon_range']['max']}g")
            
            for target, key in [(90, 'for_90_accuracy'), (85, 'for_85_accuracy')]:
                if insights['optimal_epoch_range'][key]:
                    data = insights['optimal_epoch_range'][key]
                    print(f"     • For ≥{target}%: ~{data['avg_epochs']} epochs, ~{data['avg_carbon']}g CO₂")
    
    print("\n\n✅ Recommendation model trained and ready!")
    print("   Use: from recommendation_model import CarbonRecommendationModel")
    print("   model = CarbonRecommendationModel().load_data().prepare_features()")
    print("   model.load_model()")
    print("   rec = model.get_optimal_config('ResNet-34', 90)")


if __name__ == "__main__":
    main()
