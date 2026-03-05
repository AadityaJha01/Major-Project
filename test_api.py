"""Test the ML recommendation API"""
import requests
import json

response = requests.post('http://localhost:5000/api/ml-recommend', json={
    'model_name': 'ResNet-34',
    'target_accuracy': 90
})

data = response.json()

print("\n" + "="*60)
print("  ML RECOMMENDATION TEST")
print("="*60)

if 'recommendation' in data:
    rec = data['recommendation']
    print(f"\n  Model: {rec['model_name']}")
    print(f"  Target Accuracy: {rec['target_accuracy']}%")
    print("\n  RECOMMENDED PARAMETERS:")
    print(f"    • Epochs: {rec['epochs']}")
    print(f"    • Batch Size: {rec['batch_size']}")
    print(f"    • Learning Rate: {rec['learning_rate']}")
    print(f"    • Precision: {rec['precision']}")
    print("\n  PREDICTED OUTCOMES:")
    print(f"    • Accuracy: {rec['predicted_accuracy']}%")
    print(f"    • Carbon: {rec['predicted_carbon_grams']}g CO2")
    
    if 'carbon_savings_vs_avg' in rec:
        print(f"    • Savings vs Historical: {rec['carbon_savings_vs_avg']}%")
    
    if 'alternatives' in data:
        print(f"\n  ALTERNATIVES: {len(data['alternatives'])} configurations found")
        
    print("\n  ✅ API Working Correctly!")
else:
    print(f"  Error: {data.get('error', 'Unknown error')}")

print("="*60)
