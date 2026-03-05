"""
Excel Storage Module

Provides Excel-based data persistence for training runs.
No database required - all data stored in structured Excel files.
"""

import os
from typing import List, Optional
from datetime import datetime
import pandas as pd
from .models import TrainingRun, EpochMetrics
from .config import DEFAULT_CONFIG


class ExcelStorage:
    """
    Excel-based storage for training runs and analysis results.
    
    Stores data in 5 sheets:
    1. Run Metadata - Model, epochs, precision, hardware, grid
    2. Energy & Carbon - Total kWh, total CO₂
    3. Accuracy per Epoch - Epoch-level accuracy data
    4. Derived Metrics - ΔA, MCE, saturation epoch
    5. Recommendations - Analysis results
    """
    
    def __init__(self, filepath: str = "./data/training_results.xlsx"):
        self.filepath = filepath
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    def save_run(self, run: TrainingRun) -> None:
        """
        Save a single training run to Excel.
        Appends to existing data if file exists.
        """
        runs = self.load_runs()
        runs.append(run)
        self.save_runs(runs)
    
    def save_runs(self, runs: List[TrainingRun]) -> None:
        """Save multiple training runs to Excel."""
        
        # Sheet 1: Run Metadata
        metadata_records = []
        for run in runs:
            metadata_records.append({
                "Run ID": run.run_id,
                "Timestamp": run.timestamp,
                "Model Name": run.model_name,
                "Architecture": run.model_architecture,
                "Dataset": run.dataset_name,
                "Total Epochs": run.total_epochs,
                "Batch Size": run.batch_size,
                "Learning Rate": run.learning_rate,
                "Precision": run.precision,
                "Hardware": run.hardware,
                "GPU": run.gpu_name or "N/A",
                "CPU": run.cpu_name or "N/A",
                "Grid Region": run.grid_region,
                "Grid Intensity (gCO₂/kWh)": run.grid_carbon_intensity,
            })
        df_metadata = pd.DataFrame(metadata_records)
        
        # Sheet 2: Energy & Carbon
        energy_records = []
        for run in runs:
            energy_records.append({
                "Run ID": run.run_id,
                "Model Name": run.model_name,
                "Total Energy (kWh)": run.total_energy_kwh,
                "Total Carbon (gCO₂)": run.total_carbon_grams,
                "Duration (seconds)": run.duration_seconds,
                "Energy per Epoch (kWh)": run.energy_per_epoch,
                "Carbon per Epoch (gCO₂)": run.carbon_per_epoch,
                "Final Accuracy (%)": run.final_accuracy,
                "Accuracy/Energy Ratio": run.accuracy_per_energy,
            })
        df_energy = pd.DataFrame(energy_records)
        
        # Sheet 3: Accuracy per Epoch
        epoch_records = []
        for run in runs:
            for metrics in run.epoch_metrics:
                epoch_records.append({
                    "Run ID": run.run_id,
                    "Model Name": run.model_name,
                    "Epoch": metrics.epoch,
                    "Accuracy (%)": metrics.accuracy,
                    "Loss": metrics.loss,
                })
        df_epochs = pd.DataFrame(epoch_records) if epoch_records else pd.DataFrame()
        
        # Sheet 4: Derived Metrics
        derived_records = []
        for run in runs:
            for metrics in run.epoch_metrics:
                derived_records.append({
                    "Run ID": run.run_id,
                    "Model Name": run.model_name,
                    "Epoch": metrics.epoch,
                    "Accuracy (%)": metrics.accuracy,
                    "ΔAccuracy (%)": metrics.delta_accuracy,
                    "MCE (acc/kWh)": metrics.mce,
                    "Is Saturation Epoch": metrics.epoch == run.saturation_epoch,
                })
        df_derived = pd.DataFrame(derived_records) if derived_records else pd.DataFrame()
        
        # Sheet 5: Recommendations
        rec_records = []
        for run in runs:
            is_wasteful = run.saturation_epoch is not None
            rec_records.append({
                "Run ID": run.run_id,
                "Model Name": run.model_name,
                "Final Accuracy (%)": run.final_accuracy,
                "Total Carbon (gCO₂)": run.total_carbon_grams,
                "Saturation Epoch": run.saturation_epoch or "N/A",
                "Is Carbon Inefficient": is_wasteful,
                "Recommended Stop Epoch": run.saturation_epoch or run.total_epochs,
            })
        df_recommendations = pd.DataFrame(rec_records)
        
        # Write to Excel
        with pd.ExcelWriter(self.filepath, engine='openpyxl') as writer:
            df_metadata.to_excel(writer, sheet_name='Run Metadata', index=False)
            df_energy.to_excel(writer, sheet_name='Energy & Carbon', index=False)
            if not df_epochs.empty:
                df_epochs.to_excel(writer, sheet_name='Accuracy per Epoch', index=False)
            if not df_derived.empty:
                df_derived.to_excel(writer, sheet_name='Derived Metrics', index=False)
            df_recommendations.to_excel(writer, sheet_name='Recommendations', index=False)
        
        print(f"💾 Saved {len(runs)} run(s) to: {self.filepath}")
    
    def load_runs(self) -> List[TrainingRun]:
        """Load all training runs from Excel."""
        if not os.path.exists(self.filepath):
            return []
        
        try:
            # Read sheets
            df_metadata = pd.read_excel(self.filepath, sheet_name='Run Metadata')
            df_energy = pd.read_excel(self.filepath, sheet_name='Energy & Carbon')
            
            try:
                df_epochs = pd.read_excel(self.filepath, sheet_name='Accuracy per Epoch')
            except:
                df_epochs = pd.DataFrame()
            
            try:
                df_derived = pd.read_excel(self.filepath, sheet_name='Derived Metrics')
            except:
                df_derived = pd.DataFrame()
            
            try:
                df_recommendations = pd.read_excel(self.filepath, sheet_name='Recommendations')
            except:
                df_recommendations = pd.DataFrame()
            
            runs = []
            
            for _, meta_row in df_metadata.iterrows():
                run_id = meta_row['Run ID']
                
                # Get energy data
                energy_row = df_energy[df_energy['Run ID'] == run_id].iloc[0] \
                    if not df_energy.empty and run_id in df_energy['Run ID'].values else None
                
                # Get epoch metrics
                epoch_metrics = []
                if not df_epochs.empty:
                    run_epochs = df_epochs[df_epochs['Run ID'] == run_id]
                    for _, ep_row in run_epochs.iterrows():
                        metrics = EpochMetrics(
                            epoch=int(ep_row['Epoch']),
                            accuracy=float(ep_row['Accuracy (%)']),
                            loss=float(ep_row['Loss']),
                        )
                        epoch_metrics.append(metrics)
                
                # Get derived metrics
                if not df_derived.empty:
                    run_derived = df_derived[df_derived['Run ID'] == run_id]
                    for i, metrics in enumerate(epoch_metrics):
                        if i < len(run_derived):
                            der_row = run_derived.iloc[i]
                            metrics.delta_accuracy = der_row.get('ΔAccuracy (%)')
                            metrics.mce = der_row.get('MCE (acc/kWh)')
                
                # Get saturation info
                saturation_epoch = None
                if not df_recommendations.empty:
                    rec_row = df_recommendations[df_recommendations['Run ID'] == run_id]
                    if not rec_row.empty:
                        sat_val = rec_row.iloc[0].get('Saturation Epoch')
                        if sat_val != 'N/A' and pd.notna(sat_val):
                            saturation_epoch = int(sat_val)
                
                run = TrainingRun(
                    run_id=run_id,
                    timestamp=str(meta_row.get('Timestamp', '')),
                    model_name=str(meta_row.get('Model Name', '')),
                    model_architecture=str(meta_row.get('Architecture', '')),
                    dataset_name=str(meta_row.get('Dataset', '')),
                    total_epochs=int(meta_row.get('Total Epochs', 0)),
                    batch_size=int(meta_row.get('Batch Size', 32)),
                    learning_rate=float(meta_row.get('Learning Rate', 0.001)),
                    precision=str(meta_row.get('Precision', 'FP32')),
                    hardware=str(meta_row.get('Hardware', 'Unknown')),
                    gpu_name=str(meta_row.get('GPU', '')) if meta_row.get('GPU') != 'N/A' else None,
                    cpu_name=str(meta_row.get('CPU', '')) if meta_row.get('CPU') != 'N/A' else None,
                    grid_region=str(meta_row.get('Grid Region', DEFAULT_CONFIG.GRID_REGION)),
                    grid_carbon_intensity=float(meta_row.get('Grid Intensity (gCO₂/kWh)', DEFAULT_CONFIG.GRID_CARBON_INTENSITY)),
                    total_energy_kwh=float(energy_row['Total Energy (kWh)']) if energy_row is not None else 0.0,
                    duration_seconds=float(energy_row['Duration (seconds)']) if energy_row is not None else 0.0,
                    total_carbon_grams=float(energy_row['Total Carbon (gCO₂)']) if energy_row is not None else 0.0,
                    epoch_metrics=epoch_metrics,
                    saturation_epoch=saturation_epoch,
                    final_accuracy=float(energy_row['Final Accuracy (%)']) if energy_row is not None else 0.0,
                )
                runs.append(run)
            
            return runs
            
        except Exception as e:
            print(f"⚠️ Error loading runs: {e}")
            return []
    
    def export_summary(self, output_path: Optional[str] = None) -> str:
        """
        Export a summary Excel file with analysis.
        
        This is the main output file for research purposes.
        """
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"./data/carbon_analysis_{timestamp}.xlsx"
        
        runs = self.load_runs()
        if not runs:
            print("⚠️ No runs to export")
            return ""
        
        # Create summary with additional analysis
        self.save_runs(runs)
        
        print(f"📊 Exported analysis to: {output_path}")
        return output_path
    
    def get_leaderboard(self) -> pd.DataFrame:
        """
        Get a leaderboard ranking models by carbon efficiency.
        
        Returns DataFrame sorted by Accuracy/Energy ratio.
        """
        runs = self.load_runs()
        
        records = []
        for run in runs:
            records.append({
                "Rank": 0,  # Will be filled
                "Model": run.model_name,
                "Accuracy (%)": run.final_accuracy,
                "Energy (kWh)": run.total_energy_kwh,
                "Carbon (gCO₂)": run.total_carbon_grams,
                "Efficiency (Acc/kWh)": run.accuracy_per_energy,
                "Saturation Epoch": run.saturation_epoch or "N/A",
            })
        
        df = pd.DataFrame(records)
        if not df.empty:
            df = df.sort_values('Efficiency (Acc/kWh)', ascending=False)
            df['Rank'] = range(1, len(df) + 1)
        
        return df
