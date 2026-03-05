"""
Carbon Computation Engine

Implements the core carbon calculation formula:
CO₂ (grams) = E (kWh) × 920 gCO₂/kWh

Uses Tamil Nadu grid intensity as the fixed reference.
"""

from typing import List, Tuple
from .models import TrainingRun, EpochMetrics
from .config import Config, DEFAULT_CONFIG


class CarbonEngine:
    """
    Engine for carbon-related calculations.
    
    All calculations use the Tamil Nadu grid intensity (920 gCO₂/kWh).
    """
    
    def __init__(self, config: Config = DEFAULT_CONFIG):
        self.config = config
    
    def calculate_emissions(self, energy_kwh: float) -> float:
        """
        Calculate carbon emissions from energy consumption.
        
        Formula: CO₂ = E_kWh × 920 gCO₂/kWh
        
        Args:
            energy_kwh: Energy consumed in kilowatt-hours
            
        Returns:
            Carbon emissions in grams of CO₂
        """
        return energy_kwh * self.config.GRID_CARBON_INTENSITY
    
    def calculate_per_epoch_energy(self, run: TrainingRun) -> float:
        """
        Calculate approximate energy per epoch.
        
        Formula: E_epoch = E_total / N_epochs
        
        Args:
            run: Training run data
            
        Returns:
            Energy per epoch in kWh
        """
        if run.total_epochs > 0:
            return run.total_energy_kwh / run.total_epochs
        return 0.0
    
    def calculate_per_epoch_carbon(self, run: TrainingRun) -> float:
        """
        Calculate approximate carbon per epoch.
        
        Args:
            run: Training run data
            
        Returns:
            Carbon per epoch in gCO₂
        """
        energy_per_epoch = self.calculate_per_epoch_energy(run)
        return self.calculate_emissions(energy_per_epoch)
    
    def calculate_mce(
        self, 
        delta_accuracy: float, 
        energy_per_epoch: float
    ) -> float:
        """
        Calculate Marginal Carbon Efficiency (MCE).
        
        Formula: MCE_e = ΔA_e / E_epoch
        
        This tells you: "How much accuracy do I gain per unit energy?"
        
        Args:
            delta_accuracy: Accuracy improvement (percentage points)
            energy_per_epoch: Energy consumed this epoch (kWh)
            
        Returns:
            MCE value (accuracy points per kWh)
        """
        if energy_per_epoch > 0:
            return delta_accuracy / energy_per_epoch
        return 0.0
    
    def calculate_cumulative_metrics(
        self, 
        run: TrainingRun
    ) -> List[Tuple[int, float, float, float]]:
        """
        Calculate cumulative energy and carbon up to each epoch.
        
        Returns:
            List of tuples: (epoch, cumulative_energy_kwh, cumulative_carbon_g, accuracy)
        """
        energy_per_epoch = self.calculate_per_epoch_energy(run)
        results = []
        
        for i, metrics in enumerate(run.epoch_metrics):
            epoch = metrics.epoch
            cumulative_energy = energy_per_epoch * epoch
            cumulative_carbon = self.calculate_emissions(cumulative_energy)
            results.append((
                epoch,
                cumulative_energy,
                cumulative_carbon,
                metrics.accuracy,
            ))
        
        return results
    
    def estimate_savings(
        self,
        run: TrainingRun,
        optimal_stop_epoch: int,
    ) -> Tuple[float, float]:
        """
        Estimate energy and carbon saved by stopping at optimal epoch.
        
        Args:
            run: Training run data
            optimal_stop_epoch: Recommended stopping epoch
            
        Returns:
            Tuple of (energy_saved_kwh, carbon_saved_grams)
        """
        if optimal_stop_epoch >= run.total_epochs:
            return 0.0, 0.0
        
        epochs_saved = run.total_epochs - optimal_stop_epoch
        energy_saved = run.energy_per_epoch * epochs_saved
        carbon_saved = self.calculate_emissions(energy_saved)
        
        return energy_saved, carbon_saved
    
    def get_carbon_statement(self) -> str:
        """Get the standard carbon computation statement for reports."""
        return self.config.get_carbon_statement()
