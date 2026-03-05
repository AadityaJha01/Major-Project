"""
Configuration for Carbon-Aware Training Optimization Framework

Grid intensity is fixed to Tamil Nadu, India (920 gCO₂/kWh).
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Config:
    """Configuration settings for carbon-aware training optimization."""
    
    # Tamil Nadu Grid Intensity (gCO₂ per kWh)
    # Source: CEA India / Southern Grid data
    GRID_CARBON_INTENSITY: float = 920.0
    
    # Grid location identifier
    GRID_REGION: str = "Tamil Nadu, India"
    
    # Saturation Detection Thresholds
    # Minimum meaningful accuracy gain (0.1% = 0.001)
    EPSILON_ACCURACY: float = 0.001
    
    # Number of consecutive epochs below threshold to trigger saturation
    CONSECUTIVE_EPOCHS_K: int = 3
    
    # Hardware info (auto-detected or manual)
    hardware_name: str = "Unknown"
    gpu_name: Optional[str] = None
    cpu_name: Optional[str] = None
    ram_gb: Optional[float] = None
    
    # Training defaults
    default_precision: str = "FP32"
    
    def get_carbon_statement(self) -> str:
        """Returns the standard carbon computation statement for reports."""
        return (
            f"Carbon emissions are computed using a fixed grid carbon intensity "
            f"of {self.GRID_CARBON_INTENSITY} gCO₂/kWh corresponding to the "
            f"{self.GRID_REGION} electricity grid."
        )
    
    def calculate_carbon(self, energy_kwh: float) -> float:
        """
        Calculate carbon emissions from energy consumption.
        
        CO₂ (grams) = Energy (kWh) × Grid Intensity (gCO₂/kWh)
        
        Args:
            energy_kwh: Energy consumed in kilowatt-hours
            
        Returns:
            Carbon emissions in grams of CO₂
        """
        return energy_kwh * self.GRID_CARBON_INTENSITY


# Global default configuration
DEFAULT_CONFIG = Config()
