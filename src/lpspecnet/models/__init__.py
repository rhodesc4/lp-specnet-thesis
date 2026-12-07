"""Model architectures used by LP-SpecNet experiments."""

from lpspecnet.models.lpspecnet import TextureClassifier
from lpspecnet.models.ric_resnet18 import RICResNet18

__all__ = ["RICResNet18", "TextureClassifier"]
