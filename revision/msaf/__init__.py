"""Public API for the standalone revision reference modules.

No pretrained backbone or legacy training-pipeline adapter is loaded here.
"""

from .model import MSAFDetector, RINESemanticBranch, MultiScaleLocalBranch, MultiScaleFrequencyBranch, QualityAwareFusionGate
from .fsc import FewShotCalibrator, TemperatureScaling, PlattScaling, TempBiasCalibrator
from .losses import MSAFLoss
