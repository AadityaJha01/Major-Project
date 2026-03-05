"""
Flask API Server for Carbon-Aware Training

Provides endpoints for:
- Starting training with configuration
- Getting training status
- Fetching results for dashboard
"""

import os
import sys
import json
import threading
import time
from datetime import datetime
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from carbon_optimizer import (
    Config,
    CarbonAwareTracker,
    SaturationDetector,
    RecommendationEngine,
    ExcelStorage,
    TrainingRun,
)

app = Flask(__name__, static_folder='dashboard', static_url_path='')
CORS(app)

# Global state
training_status = {
    "is_training": False,
    "model_name": None,
    "current_epoch": 0,
    "total_epochs": 0,
    "current_accuracy": 0.0,
    "current_loss": 0.0,
    "progress": 0,
    "status_message": "Ready",
    "epoch_history": [],
}

training_thread = None
storage = ExcelStorage("./data/training_results.xlsx")


@app.route('/')
def index():
    """Serve the dashboard."""
    return send_from_directory('dashboard', 'index.html')


@app.route('/<path:path>')
def static_files(path):
    """Serve static files."""
    return send_from_directory('dashboard', path)


@app.route('/api/status', methods=['GET'])
def get_status():
    """Get current training status."""
    return jsonify(training_status)


@app.route('/api/runs', methods=['GET'])
def get_runs():
    """Get all training runs."""
    runs = storage.load_runs()
    return jsonify([run.to_dict() for run in runs])


@app.route('/api/leaderboard', methods=['GET'])
def get_leaderboard():
    """Get carbon efficiency leaderboard."""
    df = storage.get_leaderboard()
    return jsonify(df.to_dict('records'))


@app.route('/api/download', methods=['GET'])
def download_excel():
    """Download the training results Excel file."""
    excel_path = "./data/training_results.xlsx"
    if os.path.exists(excel_path):
        return send_from_directory(
            'data', 
            'training_results.xlsx',
            as_attachment=True,
            download_name='carbon_training_results.xlsx'
        )
    else:
        return jsonify({"error": "No training data available yet"}), 404


@app.route('/api/upload', methods=['POST'])
def upload_excel():
    """Upload and merge an Excel file with existing data."""
    import pandas as pd
    import shutil
    
    if 'file' not in request.files:
        return jsonify({"error": "No file provided"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400
    
    if not file.filename.endswith('.xlsx'):
        return jsonify({"error": "Only .xlsx files are supported"}), 400
    
    try:
        # Save uploaded file temporarily
        temp_path = "./data/uploaded_temp.xlsx"
        file.save(temp_path)
        
        # Read the uploaded file
        uploaded_dfs = {}
        sheet_names = ['Run Metadata', 'Energy & Carbon', 'Accuracy per Epoch', 'Derived Metrics', 'Recommendations']
        
        for sheet in sheet_names:
            try:
                uploaded_dfs[sheet] = pd.read_excel(temp_path, sheet_name=sheet)
            except:
                uploaded_dfs[sheet] = pd.DataFrame()
        
        # Check if existing file exists
        existing_path = "./data/training_results.xlsx"
        if os.path.exists(existing_path):
            # Merge with existing data
            with pd.ExcelWriter(existing_path, engine='openpyxl', mode='a', if_sheet_exists='overlay') as writer:
                for sheet, df in uploaded_dfs.items():
                    if not df.empty:
                        try:
                            existing_df = pd.read_excel(existing_path, sheet_name=sheet)
                            merged_df = pd.concat([existing_df, df], ignore_index=True)
                            merged_df.to_excel(writer, sheet_name=sheet, index=False)
                        except:
                            df.to_excel(writer, sheet_name=sheet, index=False)
        else:
            # Just copy the uploaded file
            shutil.copy(temp_path, existing_path)
        
        # Clean up
        os.remove(temp_path)
        
        # Reload storage
        global storage
        storage = ExcelStorage("./data/training_results.xlsx")
        
        return jsonify({"message": "File uploaded and merged successfully"})
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/train', methods=['POST'])
def start_training():
    """Start a new training run with configuration."""
    global training_thread, training_status
    
    if training_status["is_training"]:
        return jsonify({"error": "Training already in progress"}), 400
    
    config = request.json
    
    # Validate config
    required = ["model_name", "epochs", "batch_size", "learning_rate", "precision"]
    for field in required:
        if field not in config:
            return jsonify({"error": f"Missing field: {field}"}), 400
    
    # Start training in background
    training_thread = threading.Thread(
        target=run_training,
        args=(config,),
        daemon=True
    )
    training_thread.start()
    
    return jsonify({"message": "Training started", "config": config})


def run_training(config):
    """Run training in background thread."""
    global training_status
    
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms, models
    
    try:
        # Update status
        training_status.update({
            "is_training": True,
            "model_name": config["model_name"],
            "current_epoch": 0,
            "total_epochs": config["epochs"],
            "current_accuracy": 0.0,
            "current_loss": 0.0,
            "progress": 0,
            "status_message": "Initializing...",
            "epoch_history": [],
        })
        
        # Device
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Precision
        use_amp = config["precision"] == "FP16"
        scaler = torch.amp.GradScaler() if use_amp and device.type == 'cuda' else None
        
        training_status["status_message"] = "Loading dataset..."
        
        # Data transforms
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        
        train_dataset = datasets.CIFAR10(
            root='./data', train=True, download=True, transform=transform_train
        )
        test_dataset = datasets.CIFAR10(
            root='./data', train=False, download=True, transform=transform_test
        )
        
        train_loader = DataLoader(
            train_dataset, 
            batch_size=config["batch_size"], 
            shuffle=True, 
            num_workers=0  # Windows compatibility
        )
        test_loader = DataLoader(
            test_dataset, 
            batch_size=config["batch_size"], 
            shuffle=False, 
            num_workers=0
        )
        
        training_status["status_message"] = "Building model..."
        
        # Create model
        model = create_model(config["model_name"]).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(
            model.parameters(), 
            lr=config["learning_rate"], 
            momentum=0.9, 
            weight_decay=5e-4
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=config["epochs"]
        )
        
        # Carbon tracking
        app_config = Config()
        app_config.hardware_name = str(device)
        if device.type == 'cuda':
            app_config.gpu_name = torch.cuda.get_device_name(0)
        
        tracker = CarbonAwareTracker(
            model_name=config["model_name"],
            dataset_name="CIFAR-10",
            config=app_config,
            output_dir="./data",
        )
        
        training_status["status_message"] = "Starting training..."
        tracker.start()
        
        # Training loop
        for epoch in range(1, config["epochs"] + 1):
            training_status["status_message"] = f"Training epoch {epoch}/{config['epochs']}..."
            
            # Train
            model.train()
            running_loss = 0.0
            
            for batch_idx, (data, target) in enumerate(train_loader):
                data, target = data.to(device), target.to(device)
                
                optimizer.zero_grad()
                
                if use_amp and scaler:
                    with torch.amp.autocast(device_type='cuda'):
                        output = model(data)
                        loss = criterion(output, target)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    output = model(data)
                    loss = criterion(output, target)
                    loss.backward()
                    optimizer.step()
                
                running_loss += loss.item()
            
            avg_loss = running_loss / len(train_loader)
            
            # Evaluate
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for data, target in test_loader:
                    data, target = data.to(device), target.to(device)
                    outputs = model(data)
                    _, predicted = torch.max(outputs.data, 1)
                    total += target.size(0)
                    correct += (predicted == target).sum().item()
            
            accuracy = 100 * correct / total
            
            # Log to tracker
            tracker.log_epoch(epoch, accuracy, avg_loss)
            
            # Update status
            training_status.update({
                "current_epoch": epoch,
                "current_accuracy": accuracy,
                "current_loss": avg_loss,
                "progress": int((epoch / config["epochs"]) * 100),
            })
            training_status["epoch_history"].append({
                "epoch": epoch,
                "accuracy": accuracy,
                "loss": avg_loss,
            })
            
            scheduler.step()
        
        # Stop tracking
        training_status["status_message"] = "Finalizing..."
        run = tracker.stop(
            total_epochs=config["epochs"],
            batch_size=config["batch_size"],
            learning_rate=config["learning_rate"],
            precision=config["precision"],
            model_architecture=config["model_name"],
        )
        
        # Analyze
        detector = SaturationDetector(app_config)
        analysis = detector.analyze_diminishing_returns(run)
        run.saturation_epoch = analysis.get("saturation_epoch")
        
        # Save
        storage.save_run(run)
        
        training_status.update({
            "is_training": False,
            "status_message": f"Complete! Final accuracy: {run.final_accuracy:.2f}%",
            "progress": 100,
        })
        
    except Exception as e:
        training_status.update({
            "is_training": False,
            "status_message": f"Error: {str(e)}",
        })
        raise


def create_model(model_name: str, num_classes: int = 10):
    """Create a model adapted for CIFAR-10."""
    import torch.nn as nn
    from torchvision import models
    
    model_name = model_name.lower().replace("-", "_").replace(" ", "_")
    
    if "simple" in model_name or "cnn" in model_name:
        # Simple CNN - lightweight and fast for demo
        model = nn.Sequential(
            # Conv Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.25),
            
            # Conv Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.25),
            
            # Conv Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.25),
            
            # Classifier
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )
    elif "resnet18" in model_name:
        model = models.resnet18(weights=None, num_classes=num_classes)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    elif "resnet34" in model_name:
        model = models.resnet34(weights=None, num_classes=num_classes)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    elif "resnet50" in model_name:
        model = models.resnet50(weights=None, num_classes=num_classes)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    elif "mobilenet" in model_name:
        model = models.mobilenet_v2(weights=None, num_classes=num_classes)
    elif "efficientnet" in model_name:
        model = models.efficientnet_b0(weights=None, num_classes=num_classes)
    elif "vgg16" in model_name:
        model = models.vgg16_bn(weights=None, num_classes=num_classes)
    elif "densenet" in model_name:
        model = models.densenet121(weights=None, num_classes=num_classes)
    else:
        # Default to Simple CNN
        model = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )
    
    return model


# ========== ML-POWERED RECOMMENDATION API ==========

# Initialize ML recommendation model
ml_recommender = None

def get_ml_recommender():
    """Lazy load the ML recommendation model."""
    global ml_recommender
    if ml_recommender is None:
        try:
            from recommendation_model import CarbonRecommendationModel
            ml_recommender = CarbonRecommendationModel()
            ml_recommender.load_data()
            ml_recommender.prepare_features()
            try:
                ml_recommender.load_model()
            except FileNotFoundError:
                ml_recommender.train_models()
                ml_recommender.save_model()
        except Exception as e:
            print(f"Warning: Could not load ML recommender: {e}")
            return None
    return ml_recommender


@app.route('/api/recommend', methods=['POST'])
def get_recommendation():
    """Get training recommendation based on criteria."""
    data = request.json
    mode = data.get("mode", "accuracy")
    value = float(data.get("value", 90))
    
    runs = storage.load_runs()
    if not runs:
        return jsonify({"error": "No training runs available"}), 404
    
    config = Config()
    engine = RecommendationEngine(config)
    engine.add_runs(runs)
    
    if mode == "accuracy":
        rec = engine.recommend_by_accuracy_target(value)
    elif mode == "carbon":
        rec = engine.recommend_by_carbon_budget(value)
    elif mode == "energy":
        rec = engine.recommend_by_energy_budget(value)
    else:
        return jsonify({"error": "Invalid mode"}), 400
    
    if rec:
        return jsonify(rec.to_dict())
    else:
        return jsonify({"error": "No model meets the criteria"}), 404


@app.route('/api/ml-recommend', methods=['POST'])
def get_ml_recommendation():
    """Get ML-powered training recommendation."""
    data = request.json
    model_name = data.get("model_name", "ResNet-34")
    target_accuracy = float(data.get("target_accuracy", 90))
    max_carbon = data.get("max_carbon")
    
    recommender = get_ml_recommender()
    if recommender is None:
        return jsonify({"error": "ML recommender not available"}), 500
    
    try:
        # Get optimal configuration
        rec = recommender.get_optimal_config(model_name, target_accuracy, max_carbon)
        
        # Get alternatives
        alternatives = recommender.get_all_recommendations(model_name, target_accuracy, top_n=5)
        
        return jsonify({
            "recommendation": rec,
            "alternatives": alternatives,
            "model_metrics": recommender.metrics
        })
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/ml-models', methods=['GET'])
def get_ml_models():
    """Get available models for ML recommendation."""
    recommender = get_ml_recommender()
    if recommender is None:
        return jsonify({"error": "ML recommender not available"}), 500
    
    models = []
    for model_name in recommender.label_encoders['model_name'].classes_:
        insights = recommender.get_model_insights(model_name)
        if insights:
            models.append(insights)
    
    return jsonify(models)


@app.route('/api/analytics', methods=['GET'])
def get_analytics():
    """Get comprehensive analytics for the dashboard."""
    import pandas as pd
    
    csv_path = "./data/training_data.csv"
    if not os.path.exists(csv_path):
        return jsonify({"error": "No training data available"}), 404
    
    df = pd.read_csv(csv_path)
    
    # Overall stats
    stats = {
        "total_runs": len(df),
        "total_carbon_grams": round(df['total_carbon_grams'].sum(), 2),
        "total_energy_kwh": round(df['total_energy_kwh'].sum(), 6),
        "avg_accuracy": round(df['final_accuracy'].mean(), 2),
        "max_accuracy": round(df['final_accuracy'].max(), 2),
        "models_tested": df['model_name'].nunique(),
        "total_epochs_trained": int(df['total_epochs'].sum()),
    }
    
    # Model-wise breakdown
    model_stats = []
    for model in df['model_name'].unique():
        model_df = df[df['model_name'] == model]
        model_stats.append({
            "model_name": model,
            "runs": len(model_df),
            "avg_accuracy": round(model_df['final_accuracy'].mean(), 2),
            "max_accuracy": round(model_df['final_accuracy'].max(), 2),
            "min_accuracy": round(model_df['final_accuracy'].min(), 2),
            "avg_carbon": round(model_df['total_carbon_grams'].mean(), 2),
            "total_carbon": round(model_df['total_carbon_grams'].sum(), 2),
            "avg_epochs": round(model_df['total_epochs'].mean(), 1),
            "best_efficiency": round(model_df['accuracy_per_energy'].max(), 1),
        })
    
    # Accuracy distribution by model
    accuracy_by_model = {}
    for model in df['model_name'].unique():
        model_df = df[df['model_name'] == model].sort_values('total_epochs')
        accuracy_by_model[model] = {
            "epochs": model_df['total_epochs'].tolist(),
            "accuracy": model_df['final_accuracy'].tolist(),
            "carbon": model_df['total_carbon_grams'].tolist(),
        }
    
    # Carbon efficiency rankings
    efficiency_ranking = df.nlargest(10, 'accuracy_per_energy')[
        ['model_name', 'final_accuracy', 'total_carbon_grams', 'accuracy_per_energy', 'total_epochs', 'precision']
    ].to_dict('records')
    
    # Precision comparison
    precision_stats = []
    for precision in df['precision'].unique():
        p_df = df[df['precision'] == precision]
        precision_stats.append({
            "precision": precision,
            "runs": len(p_df),
            "avg_accuracy": round(p_df['final_accuracy'].mean(), 2),
            "avg_carbon": round(p_df['total_carbon_grams'].mean(), 2),
            "avg_efficiency": round(p_df['accuracy_per_energy'].mean(), 1),
        })
    
    # Learning rate comparison
    lr_stats = []
    for lr in df['learning_rate'].unique():
        lr_df = df[df['learning_rate'] == lr]
        lr_stats.append({
            "learning_rate": lr,
            "runs": len(lr_df),
            "avg_accuracy": round(lr_df['final_accuracy'].mean(), 2),
            "avg_carbon": round(lr_df['total_carbon_grams'].mean(), 2),
        })
    
    # Carbon savings potential (if stopped at saturation)
    savings = 0
    saturated_runs = df[df['saturation_epoch'].notna()]
    for _, row in saturated_runs.iterrows():
        actual_epochs = row['total_epochs']
        sat_epoch = row['saturation_epoch']
        if sat_epoch < actual_epochs:
            carbon_per_epoch = row['total_carbon_grams'] / actual_epochs
            wasted_epochs = actual_epochs - sat_epoch
            savings += carbon_per_epoch * wasted_epochs
    
    stats['carbon_savings_potential'] = round(savings, 2)
    stats['runs_with_saturation'] = len(saturated_runs)
    
    return jsonify({
        "stats": stats,
        "model_stats": model_stats,
        "accuracy_by_model": accuracy_by_model,
        "efficiency_ranking": efficiency_ranking,
        "precision_stats": precision_stats,
        "lr_stats": lr_stats,
    })


@app.route('/api/epoch-data', methods=['GET'])
def get_epoch_data():
    """Get detailed epoch-level data for visualizations."""
    import pandas as pd
    
    excel_path = "./data/epoch_logs_for_prediction.xlsx"
    if not os.path.exists(excel_path):
        return jsonify({"error": "No epoch data available"}), 404
    
    df = pd.read_excel(excel_path)
    
    # Group by model and compute averages
    epoch_curves = {}
    for model in df['Model Name'].unique():
        model_df = df[df['Model Name'] == model]
        avg_by_epoch = model_df.groupby('Epoch').agg({
            'Accuracy (%)': 'mean',
            'Loss': 'mean',
            'MCE (acc/kWh)': 'mean',
        }).reset_index()
        
        epoch_curves[model] = {
            "epochs": avg_by_epoch['Epoch'].tolist(),
            "accuracy": [round(x, 2) for x in avg_by_epoch['Accuracy (%)'].tolist()],
            "loss": [round(x, 4) for x in avg_by_epoch['Loss'].tolist()],
            "mce": [round(x, 2) for x in avg_by_epoch['MCE (acc/kWh)'].tolist()],
        }
    
    return jsonify(epoch_curves)


@app.route('/api/retrain-model', methods=['POST'])
def retrain_recommendation_model():
    """Retrain the ML recommendation model on latest data."""
    global ml_recommender
    
    try:
        from recommendation_model import CarbonRecommendationModel
        ml_recommender = CarbonRecommendationModel()
        ml_recommender.load_data()
        ml_recommender.prepare_features()
        ml_recommender.train_models()
        ml_recommender.save_model()
        
        return jsonify({
            "message": "Model retrained successfully",
            "metrics": ml_recommender.metrics,
            "feature_importance": ml_recommender.feature_importance
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  🌿 CARBON-AWARE TRAINING SERVER")
    print("  Tamil Nadu Grid: 920 gCO₂/kWh")
    print("=" * 60)
    print("\n  Dashboard: http://localhost:5000")
    print("  API Endpoints:")
    print("    - /api/status          - Training status")
    print("    - /api/runs            - All training runs")
    print("    - /api/analytics       - Dashboard analytics")
    print("    - /api/ml-recommend    - ML-powered recommendations")
    print("    - /api/ml-models       - Available model insights")
    print("    - /api/epoch-data      - Epoch-level data")
    print("\n")
    
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
