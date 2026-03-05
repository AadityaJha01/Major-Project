"""
Recommendation Engine

Provides actionable recommendations for carbon-optimal training.
Supports multiple input modes: accuracy target, carbon budget, energy budget.
"""

from typing import List, Optional, Tuple
from dataclasses import dataclass
from .models import TrainingRun, CarbonReport
from .carbon_engine import CarbonEngine
from .saturation_detector import SaturationDetector
from .config import Config, DEFAULT_CONFIG


@dataclass
class Recommendation:
    """Structured recommendation output."""
    
    model_name: str
    recommended_stop_epoch: int
    expected_accuracy: float
    expected_energy_kwh: float
    expected_carbon_grams: float
    
    # Comparison with full training
    full_training_epochs: int
    full_training_accuracy: float
    full_training_energy_kwh: float
    full_training_carbon_grams: float
    
    # Savings
    energy_saved_kwh: float
    carbon_saved_grams: float
    epochs_saved: int
    
    # Assessment
    is_recommended_to_continue: bool
    warning_message: Optional[str] = None
    
    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "recommended_stop_epoch": self.recommended_stop_epoch,
            "expected_accuracy": self.expected_accuracy,
            "expected_energy_kwh": self.expected_energy_kwh,
            "expected_carbon_grams": self.expected_carbon_grams,
            "full_training_epochs": self.full_training_epochs,
            "full_training_accuracy": self.full_training_accuracy,
            "energy_saved_kwh": self.energy_saved_kwh,
            "carbon_saved_grams": self.carbon_saved_grams,
            "is_recommended_to_continue": self.is_recommended_to_continue,
            "warning_message": self.warning_message,
        }


class RecommendationEngine:
    """
    Smart recommendation engine for carbon-optimal training decisions.
    
    Input Modes:
    1. Accuracy Target: "I need 90% accuracy"
    2. Carbon Budget: "I can spend ≤50 gCO₂"
    3. Energy Budget: "I can use ≤0.05 kWh"
    
    Output:
    - Recommended model
    - Recommended stopping epoch
    - Expected accuracy, energy, carbon
    - Warnings if further training is wasteful
    """
    
    def __init__(self, config: Config = DEFAULT_CONFIG):
        self.config = config
        self.carbon_engine = CarbonEngine(config)
        self.saturation_detector = SaturationDetector(config)
        self.historical_runs: List[TrainingRun] = []
    
    def add_run(self, run: TrainingRun) -> None:
        """Add a training run to historical data."""
        self.historical_runs.append(run)
    
    def add_runs(self, runs: List[TrainingRun]) -> None:
        """Add multiple training runs."""
        self.historical_runs.extend(runs)
    
    def analyze_run(self, run: TrainingRun) -> CarbonReport:
        """
        Analyze a single training run and generate a carbon report.
        """
        # Detect saturation
        optimal_epoch, acc_at_stop, is_wasteful = \
            self.saturation_detector.find_optimal_stopping_epoch(run)
        
        # Update run with saturation info
        run.saturation_epoch = optimal_epoch if is_wasteful else None
        
        # Calculate potential savings
        energy_saved, carbon_saved = self.carbon_engine.estimate_savings(
            run, optimal_epoch
        )
        
        # Generate warning message
        warning = None
        if is_wasteful:
            wasted_epochs = run.total_epochs - optimal_epoch
            acc_diff = run.final_accuracy - acc_at_stop
            warning = (
                f"Training beyond epoch {optimal_epoch} yields diminishing returns. "
                f"You trained {wasted_epochs} extra epochs for only +{acc_diff:.2f}% accuracy, "
                f"wasting {carbon_saved:.2f} gCO₂."
            )
        
        return CarbonReport(
            run=run,
            recommended_stop_epoch=optimal_epoch,
            expected_accuracy_at_stop=acc_at_stop,
            energy_saved_kwh=energy_saved,
            carbon_saved_grams=carbon_saved,
            is_carbon_inefficient=is_wasteful,
            warning_message=warning,
        )
    
    def recommend_by_accuracy_target(
        self,
        target_accuracy: float,
    ) -> Optional[Recommendation]:
        """
        Find the most carbon-efficient model that meets accuracy target.
        
        Args:
            target_accuracy: Desired accuracy (e.g., 90.0 for 90%)
            
        Returns:
            Recommendation for the best model, or None if no model qualifies
        """
        candidates = []
        
        for run in self.historical_runs:
            # Find earliest epoch that meets target
            best_epoch = None
            best_accuracy = 0.0
            
            for metrics in run.epoch_metrics:
                if metrics.accuracy >= target_accuracy:
                    best_epoch = metrics.epoch
                    best_accuracy = metrics.accuracy
                    break
            
            if best_epoch is not None:
                # Calculate energy/carbon at that epoch
                energy = run.energy_per_epoch * best_epoch
                carbon = self.carbon_engine.calculate_emissions(energy)
                
                candidates.append({
                    "run": run,
                    "epoch": best_epoch,
                    "accuracy": best_accuracy,
                    "energy": energy,
                    "carbon": carbon,
                    "efficiency": best_accuracy / energy if energy > 0 else 0,
                })
        
        if not candidates:
            return None
        
        # Sort by carbon (lowest first)
        candidates.sort(key=lambda x: x["carbon"])
        best = candidates[0]
        run = best["run"]
        
        return Recommendation(
            model_name=run.model_name,
            recommended_stop_epoch=best["epoch"],
            expected_accuracy=best["accuracy"],
            expected_energy_kwh=best["energy"],
            expected_carbon_grams=best["carbon"],
            full_training_epochs=run.total_epochs,
            full_training_accuracy=run.final_accuracy,
            full_training_energy_kwh=run.total_energy_kwh,
            full_training_carbon_grams=run.total_carbon_grams,
            energy_saved_kwh=run.total_energy_kwh - best["energy"],
            carbon_saved_grams=run.total_carbon_grams - best["carbon"],
            epochs_saved=run.total_epochs - best["epoch"],
            is_recommended_to_continue=False,
            warning_message=None,
        )
    
    def recommend_by_carbon_budget(
        self,
        max_carbon_grams: float,
    ) -> Optional[Recommendation]:
        """
        Find the best model within a carbon budget.
        
        Args:
            max_carbon_grams: Maximum carbon budget (e.g., 50.0 gCO₂)
            
        Returns:
            Recommendation for highest accuracy within budget
        """
        candidates = []
        
        for run in self.historical_runs:
            # Find the best epoch within carbon budget
            energy_per_epoch = run.energy_per_epoch
            
            for metrics in run.epoch_metrics:
                energy_at_epoch = energy_per_epoch * metrics.epoch
                carbon_at_epoch = self.carbon_engine.calculate_emissions(energy_at_epoch)
                
                if carbon_at_epoch <= max_carbon_grams:
                    candidates.append({
                        "run": run,
                        "epoch": metrics.epoch,
                        "accuracy": metrics.accuracy,
                        "energy": energy_at_epoch,
                        "carbon": carbon_at_epoch,
                    })
        
        if not candidates:
            return None
        
        # Sort by accuracy (highest first)
        candidates.sort(key=lambda x: x["accuracy"], reverse=True)
        best = candidates[0]
        run = best["run"]
        
        return Recommendation(
            model_name=run.model_name,
            recommended_stop_epoch=best["epoch"],
            expected_accuracy=best["accuracy"],
            expected_energy_kwh=best["energy"],
            expected_carbon_grams=best["carbon"],
            full_training_epochs=run.total_epochs,
            full_training_accuracy=run.final_accuracy,
            full_training_energy_kwh=run.total_energy_kwh,
            full_training_carbon_grams=run.total_carbon_grams,
            energy_saved_kwh=run.total_energy_kwh - best["energy"],
            carbon_saved_grams=run.total_carbon_grams - best["carbon"],
            epochs_saved=run.total_epochs - best["epoch"],
            is_recommended_to_continue=best["carbon"] < max_carbon_grams * 0.9,
            warning_message=f"Carbon budget: {best['carbon']:.2f}/{max_carbon_grams:.2f} gCO₂ used",
        )
    
    def recommend_by_energy_budget(
        self,
        max_energy_kwh: float,
    ) -> Optional[Recommendation]:
        """
        Find the best model within an energy budget.
        
        Args:
            max_energy_kwh: Maximum energy budget (e.g., 0.05 kWh)
            
        Returns:
            Recommendation for highest accuracy within budget
        """
        # Convert to carbon and use carbon budget logic
        max_carbon = self.carbon_engine.calculate_emissions(max_energy_kwh)
        return self.recommend_by_carbon_budget(max_carbon)
    
    def rank_models_by_efficiency(self) -> List[Tuple[str, float, float]]:
        """
        Rank all historical models by carbon efficiency.
        
        Efficiency = Accuracy / Energy
        
        Returns:
            List of (model_name, efficiency, final_accuracy) sorted by efficiency
        """
        rankings = []
        
        for run in self.historical_runs:
            efficiency = run.accuracy_per_energy
            rankings.append((
                run.model_name,
                efficiency,
                run.final_accuracy,
                run.total_carbon_grams,
            ))
        
        # Sort by efficiency (highest first)
        rankings.sort(key=lambda x: x[1], reverse=True)
        return rankings
    
    def generate_recommendation_summary(
        self,
        recommendation: Recommendation,
    ) -> str:
        """Generate a human-readable recommendation summary."""
        lines = [
            "═" * 60,
            "  CARBON-OPTIMAL TRAINING RECOMMENDATION",
            "═" * 60,
            "",
            f"  🎯 Recommended Model: {recommendation.model_name}",
            f"  📍 Stop at Epoch: {recommendation.recommended_stop_epoch}",
            "",
            "  ─── EXPECTED METRICS ───",
            f"  Accuracy: {recommendation.expected_accuracy:.2f}%",
            f"  Energy: {recommendation.expected_energy_kwh:.6f} kWh",
            f"  Carbon: {recommendation.expected_carbon_grams:.2f} gCO₂",
            "",
            "  ─── SAVINGS vs FULL TRAINING ───",
            f"  Epochs Saved: {recommendation.epochs_saved}",
            f"  Energy Saved: {recommendation.energy_saved_kwh:.6f} kWh",
            f"  Carbon Saved: {recommendation.carbon_saved_grams:.2f} gCO₂",
            "",
        ]
        
        if recommendation.warning_message:
            lines.append(f"  ⚠️  {recommendation.warning_message}")
        else:
            lines.append("  ✓ This is the carbon-optimal configuration.")
        
        lines.append("═" * 60)
        
        return "\n".join(lines)
