"""
Batch Training Script - Run REAL Training 20 Times

This script runs actual model training with GPU acceleration.
Each run uses different random configurations to populate the leaderboard.
UPDATED: Now appends to existing Excel file instead of overwriting.

Usage: python batch_train.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from codecarbon import EmissionsTracker
import pandas as pd
import numpy as np
import uuid
import random
import os
import time
from datetime import datetime

# Tamil Nadu Grid
GRID_CARBON_INTENSITY = 920  # gCO₂/kWh

# Model configurations
MODELS = ["Simple-CNN", "ResNet-18", "ResNet-34", "MobileNet-V2"]
PRECISIONS = ["FP32", "FP16"]
BATCH_SIZES = [64, 128]
LEARNING_RATES = [0.01, 0.001]
EPOCH_OPTIONS = [5, 10, 15, 20]

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥️ Device: {device}")
if device.type == 'cuda':
    print(f"   GPU: {torch.cuda.get_device_name(0)}")


def create_model(model_name, num_classes=10):
    """Create a model adapted for CIFAR-10."""
    name = model_name.lower().replace("-", "_").replace(" ", "_")
    
    if "simple" in name or "cnn" in name:
        model = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.25),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.25),
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )
    elif "resnet18" in name:
        model = models.resnet18(weights=None, num_classes=num_classes)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    elif "resnet34" in name:
        model = models.resnet34(weights=None, num_classes=num_classes)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    elif "mobilenet" in name:
        model = models.mobilenet_v2(weights=None, num_classes=num_classes)
    else:
        model = models.resnet18(weights=None, num_classes=num_classes)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    
    return model


def train_single_run(run_number, total_runs, model_name, epochs, batch_size, lr, precision):
    """Run a single training session and return metrics."""
    
    print(f"\n{'='*60}")
    print(f"  Run {run_number}/{total_runs}: {model_name}")
    print(f"  Epochs: {epochs} | Batch: {batch_size} | LR: {lr} | Precision: {precision}")
    print(f"{'='*60}")
    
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
    
    # Load data
    train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    # Create model
    model = create_model(model_name).to(device)
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # Mixed precision
    use_amp = precision == "FP16" and device.type == 'cuda'
    scaler = torch.amp.GradScaler() if use_amp else None
    
    # Epoch metrics
    epoch_metrics = []
    
    # Start carbon tracking (location set via .codecarbon.config)
    tracker = EmissionsTracker(
        project_name=model_name, 
        log_level="error",
        save_to_file=False  # We save our own combined CSV
    )
    tracker.start()
    start_time = time.time()
    
    # Training loop
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            
            if use_amp:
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
        prev_acc = epoch_metrics[-1]["accuracy"] if epoch_metrics else 0
        delta_acc = accuracy - prev_acc
        
        epoch_metrics.append({
            "epoch": epoch,
            "accuracy": round(accuracy, 2),
            "loss": round(avg_loss, 4),
            "delta_accuracy": round(delta_acc, 3),
        })
        
        print(f"   Epoch {epoch}/{epochs}: Acc={accuracy:.2f}%, Loss={avg_loss:.4f}")
        scheduler.step()
    
    # Stop tracking
    emissions = tracker.stop()
    duration = time.time() - start_time
    energy_kwh = tracker.final_emissions_data.energy_consumed
    carbon_grams = energy_kwh * GRID_CARBON_INTENSITY
    
    # Detect saturation
    saturation_epoch = None
    if epochs > 5:
        for i in range(2, len(epoch_metrics)):
            recent = [epoch_metrics[j]["delta_accuracy"] for j in range(max(0, i-2), i+1)]
            if all(d < 0.5 for d in recent):
                saturation_epoch = epoch_metrics[i-2]["epoch"]
                break
    
    run_id = str(uuid.uuid4())[:8]
    
    result = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(),
        "model_name": model_name,
        "dataset": "CIFAR-10",
        "total_epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "precision": precision,
        "hardware": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == 'cuda' else "N/A",
        "final_accuracy": epoch_metrics[-1]["accuracy"],
        "final_loss": epoch_metrics[-1]["loss"],
        "total_energy_kwh": round(energy_kwh, 6),
        "total_carbon_grams": round(carbon_grams, 2),
        "duration_seconds": round(duration, 1),
        "saturation_epoch": saturation_epoch,
        "epoch_metrics": epoch_metrics,
    }
    
    print(f"\n   ✅ Complete: {result['final_accuracy']:.2f}% accuracy, {result['total_carbon_grams']:.2f} gCO₂")
    
    return result


def save_run(run):
    """Save a SINGLE run to Excel, appending to existing data."""
    output_path = "./data/training_results.xlsx"
    os.makedirs("./data", exist_ok=True)
    
    # Wrap run in list for list comprehension compatibility
    runs = [run]
    
    # 1. Create DataFrames for the NEW run
    
    # Sheet 1: Run Metadata
    new_metadata = pd.DataFrame([{
        "Run ID": r["run_id"],
        "Timestamp": r["timestamp"],
        "Model Name": r["model_name"],
        "Dataset": r["dataset"],
        "Total Epochs": r["total_epochs"],
        "Batch Size": r["batch_size"],
        "Learning Rate": r["learning_rate"],
        "Precision": r["precision"],
        "Hardware": r["hardware"],
        "GPU": r["gpu"],
        "Grid Region": "Tamil Nadu, India",
        "Grid Intensity (gCO₂/kWh)": GRID_CARBON_INTENSITY,
    } for r in runs])
    
    # Sheet 2: Energy & Carbon
    new_energy = pd.DataFrame([{
        "Run ID": r["run_id"],
        "Model Name": r["model_name"],
        "Total Energy (kWh)": r["total_energy_kwh"],
        "Total Carbon (gCO₂)": r["total_carbon_grams"],
        "Duration (seconds)": r["duration_seconds"],
        "Energy per Epoch (kWh)": round(r["total_energy_kwh"] / r["total_epochs"], 6),
        "Carbon per Epoch (gCO₂)": round(r["total_carbon_grams"] / r["total_epochs"], 2),
        "Final Accuracy (%)": r["final_accuracy"],
        "Accuracy/Energy Ratio": round(r["final_accuracy"] / r["total_energy_kwh"], 1) if r["total_energy_kwh"] > 0 else 0,
    } for r in runs])
    
    # Sheet 3: Accuracy per Epoch
    acc_records = []
    for r in runs:
        for m in r["epoch_metrics"]:
            acc_records.append({
                "Run ID": r["run_id"],
                "Model Name": r["model_name"],
                "Epoch": m["epoch"],
                "Accuracy (%)": m["accuracy"],
                "Loss": m["loss"],
            })
    new_accuracy = pd.DataFrame(acc_records)
    
    # Sheet 4: Derived Metrics
    derived_records = []
    for r in runs:
        energy_per_epoch = r["total_energy_kwh"] / r["total_epochs"]
        for m in r["epoch_metrics"]:
            derived_records.append({
                "Run ID": r["run_id"],
                "Model Name": r["model_name"],
                "Epoch": m["epoch"],
                "Accuracy (%)": m["accuracy"],
                "ΔAccuracy (%)": m["delta_accuracy"],
                "MCE (acc/kWh)": round(m["delta_accuracy"] / energy_per_epoch, 2) if energy_per_epoch > 0 else 0,
                "Is Saturation Epoch": m["epoch"] == r["saturation_epoch"],
            })
    new_derived = pd.DataFrame(derived_records)
    
    # Sheet 5: Recommendations
    new_rec = pd.DataFrame([{
        "Run ID": r["run_id"],
        "Model Name": r["model_name"],
        "Final Accuracy (%)": r["final_accuracy"],
        "Total Carbon (gCO₂)": r["total_carbon_grams"],
        "Saturation Epoch": r["saturation_epoch"] if r["saturation_epoch"] else "N/A",
        "Is Carbon Inefficient": r["saturation_epoch"] is not None,
        "Recommended Stop Epoch": r["saturation_epoch"] if r["saturation_epoch"] else r["total_epochs"],
    } for r in runs])
    
    new_dfs = {
        'Run Metadata': new_metadata,
        'Energy & Carbon': new_energy,
        'Accuracy per Epoch': new_accuracy,
        'Derived Metrics': new_derived,
        'Recommendations': new_rec
    }
    
    # 2. Load Existing Data
    existing_dfs = {}
    sheet_names = ['Run Metadata', 'Energy & Carbon', 'Accuracy per Epoch', 'Derived Metrics', 'Recommendations']
    
    if os.path.exists(output_path):
        for sheet in sheet_names:
            try:
                existing_dfs[sheet] = pd.read_excel(output_path, sheet_name=sheet)
            except:
                existing_dfs[sheet] = pd.DataFrame()
    else:
        for sheet in sheet_names:
            existing_dfs[sheet] = pd.DataFrame()
            
    # 3. Concatenate
    final_dfs = {}
    for sheet in sheet_names:
        if not existing_dfs[sheet].empty:
            final_dfs[sheet] = pd.concat([existing_dfs[sheet], new_dfs[sheet]], ignore_index=True)
        else:
            final_dfs[sheet] = new_dfs[sheet]
            
    # 4. Write Back
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        for sheet, df in final_dfs.items():
            df.to_excel(writer, sheet_name=sheet, index=False)
    
    print(f"💾 Saved run {run['run_id']} to: {output_path} (Appended)")

    # --- SAVE PREDICTION LOG (FLAT FILE) ---
    pred_file = "./data/epoch_logs_for_prediction.xlsx"
    
    # Merge run data for flat log
    flat_rows = []
    for m in run["epoch_metrics"]:
        energy_per_epoch = run["total_energy_kwh"] / run["total_epochs"]
        mce = m["delta_accuracy"] / energy_per_epoch if energy_per_epoch > 0 else 0
        
        flat_rows.append({
            "Run ID": run["run_id"], 
            "Model Name": run["model_name"], 
            "Dataset": "CIFAR-10", 
            "Hardware": str(run["hardware"]),
            "Total Epochs": run["total_epochs"], 
            "Batch Size": run["batch_size"], 
            "Learning Rate": run["learning_rate"], 
            "Precision": run["precision"],
            "Epoch": m["epoch"], 
            "Accuracy (%)": m["accuracy"], 
            "Loss": m["loss"], 
            "ΔAccuracy (%)": m["delta_accuracy"], 
            "MCE (acc/kWh)": round(mce, 2), 
            "Is Saturation Epoch": m["epoch"] == run["saturation_epoch"]
        })
    
    df_new_pred = pd.DataFrame(flat_rows)
    
    if os.path.exists(pred_file):
        try:
            with pd.ExcelWriter(pred_file, engine='openpyxl', mode='a', if_sheet_exists='overlay') as writer:
                # Load existing to find start row? No, overlay overwrites if not careful.
                # Safer to read-concat-write for single sheet.
                pass 
            # Revert to read-concat-write
            df_old_pred = pd.read_excel(pred_file)
            df_combined = pd.concat([df_old_pred, df_new_pred], ignore_index=True)
            df_combined.to_excel(pred_file, index=False)
        except:
            df_new_pred.to_excel(pred_file, index=False)
    else:
        df_new_pred.to_excel(pred_file, index=False)
        
    print(f"   + Prediction log updated: {pred_file}")

    # --- SAVE COMBINED CSV (All data in one place) ---
    combined_csv = "./data/training_data.csv"
    
    combined_row = {
        "run_id": run["run_id"],
        "timestamp": run["timestamp"],
        "model_name": run["model_name"],
        "dataset": run["dataset"],
        "total_epochs": run["total_epochs"],
        "batch_size": run["batch_size"],
        "learning_rate": run["learning_rate"],
        "precision": run["precision"],
        "hardware": run["hardware"],
        "gpu": run["gpu"],
        "final_accuracy": run["final_accuracy"],
        "final_loss": run["final_loss"],
        "total_energy_kwh": run["total_energy_kwh"],
        "total_carbon_grams": run["total_carbon_grams"],
        "duration_seconds": run["duration_seconds"],
        "saturation_epoch": run["saturation_epoch"],
        "grid_region": "Tamil Nadu, India",
        "grid_intensity_gco2_kwh": GRID_CARBON_INTENSITY,
        "energy_per_epoch_kwh": round(run["total_energy_kwh"] / run["total_epochs"], 6),
        "carbon_per_epoch_grams": round(run["total_carbon_grams"] / run["total_epochs"], 2),
        "accuracy_per_energy": round(run["final_accuracy"] / run["total_energy_kwh"], 1) if run["total_energy_kwh"] > 0 else 0,
    }
    
    df_combined_csv = pd.DataFrame([combined_row])
    
    if os.path.exists(combined_csv):
        df_old = pd.read_csv(combined_csv)
        df_merged = pd.concat([df_old, df_combined_csv], ignore_index=True)
        df_merged.to_csv(combined_csv, index=False)
    else:
        df_combined_csv.to_csv(combined_csv, index=False)
    
    print(f"   + Combined CSV updated: {combined_csv}")


def main():
    print("\n" + "="*60)
    print("  🔋 BATCH TRAINING - 15 REAL RUNS (Epochs 20-25)")
    print("="*60)
    
    # --- AUTO BACKUP DATA ---
    import shutil
    from datetime import datetime
    
    backup_dir = "./data/backups"
    os.makedirs(backup_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    files_to_backup = [
        "./data/training_data.csv",
        "./data/training_results.xlsx",
        "./data/epoch_logs_for_prediction.xlsx"
    ]
    
    for src in files_to_backup:
        if os.path.exists(src):
            filename = os.path.basename(src)
            dst = f"{backup_dir}/{timestamp}_{filename}"
            shutil.copy(src, dst)
            print(f"   📦 Backed up: {filename}")
    
    print("")
    
    total_runs = 15
    all_results = []
    
    for i in range(1, total_runs + 1):
        # Random configuration
        model_name = random.choice(MODELS)
        epochs = random.randint(20, 25)
        batch_size = random.choice(BATCH_SIZES)
        lr = random.choice(LEARNING_RATES)
        precision = random.choice(PRECISIONS)
        
        try:
            result = train_single_run(i, total_runs, model_name, epochs, batch_size, lr, precision)
            all_results.append(result)
            
            # Save IMMEDIATELY using append logic
            save_run(result)
            
        except KeyboardInterrupt:
            print("\n🛑 Training interrupted by user.")
            break
        except Exception as e:
            print(f"   ❌ Run {i} failed: {e}")
            continue
    
    print("\n" + "="*60)
    print("  🎉 BATCH TRAINING SESSION COMPLETE!")
    print("="*60)


if __name__ == "__main__":
    main()
