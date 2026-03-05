# ⚡ Carbon-Aware Training Optimizer

A comprehensive framework for measuring, visualizing, and optimizing the carbon footprint of deep learning models. Fixed to the **Tamil Nadu, India Grid** (920 gCO₂/kWh).

## 🌟 Features

- **Real-time Carbon Tracking**: Measures gCO₂ and kWh during training
- **Interactive Dashboard**: Visualize training progress and carbon efficiency
- **GPU Acceleration**: Supports NVIDIA GPUs (RTX 4050 tested)
- **Model Leaderboard**: Rank models by "Accuracy per kWh" efficiency
- **Single CSV Output**: All data in one `data/training_data.csv` file
- **Data Protection**: Auto-backup before each training session

## 🛠️ Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Start Dashboard
```bash
python server.py
```
Then open: http://localhost:5000

### 3. Run Batch Training (10 runs)
```bash
python batch_train.py
```

## 📂 Project Structure

```
codecarbon/
├── server.py              # Flask API server + dashboard
├── batch_train.py         # Batch training script (auto-appends to CSV)
├── .codecarbon.config     # Locks location to Tamil Nadu
├── requirements.txt       # Python dependencies
├── README.md              # This file
├── DETAILS.md             # Research paper details
├── carbon_optimizer/      # Core library
├── dashboard/             # Web dashboard (HTML/CSS/JS)
├── colab/                 # Google Colab notebooks
└── data/
    ├── training_data.csv           # 📊 MAIN DATA FILE (all runs)
    ├── training_results.xlsx       # Detailed Excel with multiple sheets
    └── epoch_logs_for_prediction.xlsx  # ML-ready epoch-level data
```

## 🔒 Data Security

- **Auto-Backup**: Before batch training, data is backed up to `data/backups/`
- **Append Mode**: All scripts append to existing data, never overwrite
- **Location Locked**: `.codecarbon.config` ensures Tamil Nadu grid always

## 📊 Output Data Format

The `data/training_data.csv` contains:
| Column | Description |
|--------|-------------|
| run_id | Unique identifier |
| model_name | Model architecture |
| total_epochs | Number of epochs |
| batch_size | Training batch size |
| learning_rate | Learning rate used |
| precision | FP32 or FP16 |
| final_accuracy | Final test accuracy (%) |
| total_energy_kwh | Energy consumed |
| total_carbon_grams | CO₂ emitted |
| accuracy_per_energy | Efficiency metric |

## 🎯 For Research Paper

See `DETAILS.md` for:
- Mathematical formulations (Energy, Carbon, MCE)
- Methodology and algorithms
- Literature survey
- Empirical findings (FP16 impact, saturation analysis)

---
*Built for Carbon-Aware Artificial Intelligence | Tamil Nadu Grid: 920 gCO₂/kWh*
