"""
Saturation Detection System

Implements carbon-accuracy diminishing returns detection.
Identifies the carbon-optimal stopping epoch.
"""

from typing import List, Optional, Tuple
from .models import TrainingRun, EpochMetrics
from .config import Config, DEFAULT_CONFIG


class SaturationDetector:
    """
    Detects when training enters the carbon-inefficient saturation zone.
    
    Key Insight:
    - Accuracy improves rapidly in early epochs, slowly in later epochs
    - Energy accumulates linearly with time
    - This creates a non-linear accuracy vs energy curve
    
    Stopping Condition:
    - Training should stop when ΔA_e < ε for k consecutive epochs
    """
    
    def __init__(self, config: Config = DEFAULT_CONFIG):
        self.config = config
        self.epsilon = config.EPSILON_ACCURACY  # 0.1% by default
        self.k = config.CONSECUTIVE_EPOCHS_K    # 3 by default
    
    def calculate_accuracy_gains(
        self, 
        epoch_metrics: List[EpochMetrics]
    ) -> List[float]:
        """
        Calculate accuracy gain for each epoch.
        
        Formula: ΔA_e = A_e - A_{e-1}
        
        Returns:
            List of accuracy gains per epoch
        """
        gains = []
        for i, metrics in enumerate(epoch_metrics):
            if i == 0:
                gains.append(metrics.accuracy)  # First epoch: all accuracy is gain
            else:
                prev_accuracy = epoch_metrics[i - 1].accuracy
                gains.append(metrics.accuracy - prev_accuracy)
        return gains
    
    def detect_saturation_epoch(
        self, 
        epoch_metrics: List[EpochMetrics],
        epsilon: Optional[float] = None,
        k: Optional[int] = None,
    ) -> Optional[int]:
        """
        Detect the epoch where training enters saturation.
        
        Saturation occurs when accuracy improvement drops below threshold
        for k consecutive epochs.
        
        Args:
            epoch_metrics: List of epoch metrics with accuracy
            epsilon: Minimum meaningful accuracy gain (default: 0.001 = 0.1%)
            k: Number of consecutive epochs below threshold (default: 3)
            
        Returns:
            Saturation epoch number, or None if not saturated
        """
        epsilon = epsilon if epsilon is not None else self.epsilon
        k = k if k is not None else self.k
        
        if len(epoch_metrics) < k + 1:
            return None  # Not enough data
        
        gains = self.calculate_accuracy_gains(epoch_metrics)
        consecutive_below = 0
        
        for i, gain in enumerate(gains):
            if gain < epsilon:
                consecutive_below += 1
                if consecutive_below >= k:
                    # Saturation detected! Return the epoch before the streak started
                    saturation_start = i - k + 1
                    if saturation_start > 0:
                        return epoch_metrics[saturation_start - 1].epoch
                    else:
                        return epoch_metrics[0].epoch
            else:
                consecutive_below = 0
        
        return None  # No saturation detected
    
    def find_optimal_stopping_epoch(
        self,
        run: TrainingRun,
    ) -> Tuple[int, float, bool]:
        """
        Find the carbon-optimal stopping epoch.
        
        Returns:
            Tuple of:
            - optimal_epoch: Recommended stopping epoch
            - accuracy_at_stop: Expected accuracy at stop epoch
            - is_wasteful: True if training beyond this is wasteful
        """
        saturation_epoch = self.detect_saturation_epoch(run.epoch_metrics)
        
        if saturation_epoch is not None:
            # Find accuracy at saturation epoch
            for metrics in run.epoch_metrics:
                if metrics.epoch == saturation_epoch:
                    return saturation_epoch, metrics.accuracy, True
        
        # No saturation detected - training was efficient
        return run.total_epochs, run.final_accuracy, False
    
    def analyze_diminishing_returns(
        self,
        run: TrainingRun,
    ) -> dict:
        """
        Comprehensive diminishing returns analysis.
        
        Returns dict with:
        - saturation_epoch: Where saturation starts
        - optimal_stop_epoch: Recommended stopping point
        - wasted_epochs: Epochs trained beyond optimum
        - accuracy_lost: Accuracy difference if stopped at optimum
        - efficiency_ratio: Ratio of useful to total training
        """
        saturation_epoch = self.detect_saturation_epoch(run.epoch_metrics)
        optimal_epoch, accuracy_at_stop, is_wasteful = \
            self.find_optimal_stopping_epoch(run)
        
        wasted_epochs = 0
        accuracy_difference = 0.0
        
        if is_wasteful and saturation_epoch:
            wasted_epochs = run.total_epochs - saturation_epoch
            accuracy_difference = run.final_accuracy - accuracy_at_stop
        
        efficiency_ratio = 1.0
        if run.total_epochs > 0:
            useful_epochs = run.total_epochs - wasted_epochs
            efficiency_ratio = useful_epochs / run.total_epochs
        
        return {
            "saturation_epoch": saturation_epoch,
            "optimal_stop_epoch": optimal_epoch,
            "wasted_epochs": wasted_epochs,
            "accuracy_difference": accuracy_difference,
            "efficiency_ratio": efficiency_ratio,
            "is_carbon_inefficient": is_wasteful,
            "threshold_epsilon": self.epsilon,
            "consecutive_k": self.k,
        }
    
    def get_recommendation_message(
        self,
        run: TrainingRun,
    ) -> str:
        """
        Generate a human-readable recommendation.
        """
        analysis = self.analyze_diminishing_returns(run)
        
        if not analysis["is_carbon_inefficient"]:
            return (
                f"✓ Training was carbon-efficient. "
                f"No premature saturation detected."
            )
        
        saturation = analysis["saturation_epoch"]
        wasted = analysis["wasted_epochs"]
        acc_diff = analysis["accuracy_difference"]
        
        return (
            f"⚠ Carbon Inefficiency Detected!\n"
            f"  → {run.model_name} reached saturation at epoch {saturation}\n"
            f"  → {wasted} epochs were trained beyond optimal point\n"
            f"  → Additional accuracy gained: only +{acc_diff:.2f}%\n"
            f"  → Recommendation: Stop training at epoch {saturation}"
        )
