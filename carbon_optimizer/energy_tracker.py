"""
Energy Tracker Module

Wraps CodeCarbon to provide real energy measurements during training.
Records epoch-level metrics for carbon-accuracy analysis.
"""

import time
from typing import Callable, Optional, List
from codecarbon import EmissionsTracker
from .models import TrainingRun, EpochMetrics
from .config import Config, DEFAULT_CONFIG


class CarbonAwareTracker:
    """
    Tracks energy consumption and accuracy during ML training.
    
    Uses CodeCarbon for real hardware energy measurements.
    Provides epoch-level callbacks for accuracy logging.
    """
    
    def __init__(
        self,
        model_name: str,
        dataset_name: str = "",
        config: Config = DEFAULT_CONFIG,
        output_dir: str = "./data",
    ):
        """
        Initialize the carbon-aware tracker.
        
        Args:
            model_name: Name of the model being trained
            dataset_name: Name of the dataset
            config: Configuration settings
            output_dir: Directory for CodeCarbon logs
        """
        self.model_name = model_name
        self.dataset_name = dataset_name
        self.config = config
        self.output_dir = output_dir
        
        # CodeCarbon tracker
        self._tracker: Optional[EmissionsTracker] = None
        
        # Epoch metrics storage
        self.epoch_metrics: List[EpochMetrics] = []
        self.current_epoch = 0
        
        # Timing
        self._start_time: Optional[float] = None
        self._end_time: Optional[float] = None
        
        # Training run data
        self._run: Optional[TrainingRun] = None
    
    def start(self) -> None:
        """Start energy tracking."""
        self._tracker = EmissionsTracker(
            project_name=self.model_name,
            output_dir=self.output_dir,
            log_level="error",  # Quiet mode, location set via .codecarbon.config
        )
        self._tracker.start()
        self._start_time = time.time()
        self.epoch_metrics = []
        self.current_epoch = 0
        print(f"🔋 Carbon tracking started for: {self.model_name}")
        print(f"   Grid: {self.config.GRID_REGION} ({self.config.GRID_CARBON_INTENSITY} gCO₂/kWh)")
    
    def log_epoch(self, epoch: int, accuracy: float, loss: float) -> None:
        """
        Log metrics for a completed epoch.
        
        Args:
            epoch: Epoch number (1-indexed)
            accuracy: Validation accuracy (0-100 scale)
            loss: Training/validation loss
        """
        metrics = EpochMetrics(
            epoch=epoch,
            accuracy=accuracy,
            loss=loss,
        )
        self.epoch_metrics.append(metrics)
        self.current_epoch = epoch
        
        # Calculate delta accuracy if not first epoch
        if len(self.epoch_metrics) > 1:
            prev_accuracy = self.epoch_metrics[-2].accuracy
            metrics.delta_accuracy = accuracy - prev_accuracy
        else:
            metrics.delta_accuracy = accuracy  # First epoch: full accuracy is the gain
        
        print(f"   Epoch {epoch}: Accuracy={accuracy:.2f}%, ΔA={metrics.delta_accuracy:+.3f}%")
    
    def stop(
        self,
        total_epochs: int = 0,
        batch_size: int = 32,
        learning_rate: float = 0.001,
        precision: str = "FP32",
        model_architecture: str = "",
    ) -> TrainingRun:
        """
        Stop tracking and create a TrainingRun record.
        
        Args:
            total_epochs: Total number of epochs trained
            batch_size: Batch size used
            learning_rate: Learning rate used
            precision: Numerical precision (FP32, FP16, etc.)
            model_architecture: Architecture description
            
        Returns:
            TrainingRun object with all metrics
        """
        self._end_time = time.time()
        
        # Stop CodeCarbon and get emissions
        emissions = self._tracker.stop()
        
        # Get energy in kWh (CodeCarbon returns this)
        energy_kwh = self._tracker.final_emissions_data.energy_consumed
        
        # Calculate carbon using our Tamil Nadu grid intensity
        carbon_grams = self.config.calculate_carbon(energy_kwh)
        
        # Calculate duration
        duration = self._end_time - self._start_time
        
        # Get final accuracy
        final_accuracy = self.epoch_metrics[-1].accuracy if self.epoch_metrics else 0.0
        
        # Determine total epochs
        if total_epochs == 0:
            total_epochs = len(self.epoch_metrics)
        
        # Create training run
        self._run = TrainingRun(
            model_name=self.model_name,
            model_architecture=model_architecture,
            dataset_name=self.dataset_name,
            total_epochs=total_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            precision=precision,
            hardware=self.config.hardware_name,
            gpu_name=self.config.gpu_name,
            cpu_name=self.config.cpu_name,
            grid_region=self.config.GRID_REGION,
            grid_carbon_intensity=self.config.GRID_CARBON_INTENSITY,
            total_energy_kwh=energy_kwh,
            duration_seconds=duration,
            total_carbon_grams=carbon_grams,
            epoch_metrics=self.epoch_metrics,
            final_accuracy=final_accuracy,
        )
        
        # Calculate MCE for each epoch
        energy_per_epoch = self._run.energy_per_epoch
        for metrics in self.epoch_metrics:
            if energy_per_epoch > 0 and metrics.delta_accuracy is not None:
                metrics.mce = metrics.delta_accuracy / energy_per_epoch
        
        print(f"\n🔋 Carbon tracking stopped")
        print(f"   Total Energy: {energy_kwh:.6f} kWh")
        print(f"   Total Carbon: {carbon_grams:.2f} gCO₂ (Tamil Nadu grid)")
        print(f"   Duration: {duration:.1f}s")
        
        return self._run
    
    @property
    def run(self) -> Optional[TrainingRun]:
        """Get the training run data (available after stop())."""
        return self._run


class EpochCallback:
    """
    Callback helper for PyTorch/Keras training loops.
    
    Usage with PyTorch:
        tracker = CarbonAwareTracker("ResNet-18")
        callback = EpochCallback(tracker)
        
        tracker.start()
        for epoch in range(num_epochs):
            # ... training code ...
            val_accuracy = evaluate(model, val_loader)
            callback(epoch + 1, val_accuracy, train_loss.item())
        run = tracker.stop(num_epochs)
    """
    
    def __init__(self, tracker: CarbonAwareTracker):
        self.tracker = tracker
    
    def __call__(self, epoch: int, accuracy: float, loss: float) -> None:
        self.tracker.log_epoch(epoch, accuracy, loss)
