"""
Data Models for Carbon-Aware Training Optimization

Defines the core data structures for tracking training runs,
epoch-level metrics, and carbon reports.
"""

from dataclasses import dataclass, field
from typing import List, Optional
from datetime import datetime
import uuid


@dataclass
class EpochMetrics:
    """Metrics captured for a single training epoch."""
    
    epoch: int
    accuracy: float  # Validation accuracy (0-100 scale)
    loss: float
    
    # Derived metrics (calculated after training)
    delta_accuracy: Optional[float] = None  # ΔA_e = A_e - A_{e-1}
    mce: Optional[float] = None  # Marginal Carbon Efficiency
    
    def to_dict(self) -> dict:
        return {
            "epoch": self.epoch,
            "accuracy": self.accuracy,
            "loss": self.loss,
            "delta_accuracy": self.delta_accuracy,
            "mce": self.mce,
        }


@dataclass
class TrainingRun:
    """Complete record of a training run with energy and carbon data."""
    
    # Identification
    run_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    # Model info
    model_name: str = ""
    model_architecture: str = ""
    dataset_name: str = ""
    
    # Training configuration
    total_epochs: int = 0
    batch_size: int = 32
    learning_rate: float = 0.001
    precision: str = "FP32"
    
    # Hardware info
    hardware: str = "Unknown"
    gpu_name: Optional[str] = None
    cpu_name: Optional[str] = None
    
    # Grid info
    grid_region: str = "Tamil Nadu, India"
    grid_carbon_intensity: float = 920.0  # gCO₂/kWh
    
    # Energy measurements (from CodeCarbon)
    total_energy_kwh: float = 0.0
    duration_seconds: float = 0.0
    
    # Carbon calculations
    total_carbon_grams: float = 0.0
    
    # Per-epoch metrics
    epoch_metrics: List[EpochMetrics] = field(default_factory=list)
    
    # Saturation analysis
    saturation_epoch: Optional[int] = None
    final_accuracy: float = 0.0
    
    @property
    def energy_per_epoch(self) -> float:
        """Approximate energy consumption per epoch (kWh)."""
        if self.total_epochs > 0:
            return self.total_energy_kwh / self.total_epochs
        return 0.0
    
    @property
    def carbon_per_epoch(self) -> float:
        """Approximate carbon emissions per epoch (gCO₂)."""
        return self.energy_per_epoch * self.grid_carbon_intensity
    
    @property
    def accuracy_per_energy(self) -> float:
        """Efficiency metric: accuracy gained per kWh."""
        if self.total_energy_kwh > 0:
            return self.final_accuracy / self.total_energy_kwh
        return 0.0
    
    def to_dict(self) -> dict:
        """Convert to dictionary for Excel export."""
        return {
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "model_name": self.model_name,
            "model_architecture": self.model_architecture,
            "dataset_name": self.dataset_name,
            "total_epochs": self.total_epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "precision": self.precision,
            "hardware": self.hardware,
            "gpu_name": self.gpu_name,
            "cpu_name": self.cpu_name,
            "grid_region": self.grid_region,
            "grid_carbon_intensity": self.grid_carbon_intensity,
            "total_energy_kwh": self.total_energy_kwh,
            "duration_seconds": self.duration_seconds,
            "total_carbon_grams": self.total_carbon_grams,
            "saturation_epoch": self.saturation_epoch,
            "final_accuracy": self.final_accuracy,
        }


@dataclass
class CarbonReport:
    """Final report with recommendations."""
    
    run: TrainingRun
    
    # Recommendation
    recommended_stop_epoch: int = 0
    expected_accuracy_at_stop: float = 0.0
    energy_saved_kwh: float = 0.0
    carbon_saved_grams: float = 0.0
    
    # Warnings
    is_carbon_inefficient: bool = False
    warning_message: Optional[str] = None
    
    def generate_summary(self) -> str:
        """Generate human-readable recommendation summary."""
        lines = [
            f"═══════════════════════════════════════════════════════════",
            f"  CARBON-AWARE TRAINING REPORT",
            f"═══════════════════════════════════════════════════════════",
            f"",
            f"  Model: {self.run.model_name}",
            f"  Dataset: {self.run.dataset_name}",
            f"  Grid: {self.run.grid_region} ({self.run.grid_carbon_intensity} gCO₂/kWh)",
            f"",
            f"  ─── ENERGY & CARBON ───",
            f"  Total Energy: {self.run.total_energy_kwh:.6f} kWh",
            f"  Total Carbon: {self.run.total_carbon_grams:.2f} gCO₂",
            f"  Duration: {self.run.duration_seconds:.1f} seconds",
            f"",
            f"  ─── TRAINING RESULTS ───",
            f"  Final Accuracy: {self.run.final_accuracy:.2f}%",
            f"  Training Epochs: {self.run.total_epochs}",
            f"  Saturation Epoch: {self.run.saturation_epoch or 'Not detected'}",
            f"",
        ]
        
        if self.is_carbon_inefficient:
            lines.extend([
                f"  ⚠️  CARBON INEFFICIENCY DETECTED",
                f"  ─────────────────────────────────",
                f"  Recommended Stop Epoch: {self.recommended_stop_epoch}",
                f"  Accuracy at Stop: {self.expected_accuracy_at_stop:.2f}%",
                f"  Energy Saved: {self.energy_saved_kwh:.6f} kWh",
                f"  Carbon Saved: {self.carbon_saved_grams:.2f} gCO₂",
                f"",
                f"  {self.warning_message}",
            ])
        else:
            lines.append(f"  ✓ Training completed within carbon-efficient bounds.")
        
        lines.append(f"═══════════════════════════════════════════════════════════")
        
        return "\n".join(lines)
