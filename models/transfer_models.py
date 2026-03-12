# models/transfer_models.py

import torch.nn as nn
from torchvision import models


def _replace_classifier(model, in_features: int, num_classes: int):
    return nn.Linear(in_features, num_classes)


def create_resnet18(num_classes: int, pretrained: bool = True) -> nn.Module:
    model = models.resnet18(pretrained=pretrained)
    in_features = model.fc.in_features
    model.fc = _replace_classifier(model, in_features, num_classes)
    return model


def create_mobilenet_v2(num_classes: int, pretrained: bool = True) -> nn.Module:
    model = models.mobilenet_v2(pretrained=pretrained)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def create_efficientnet_b0(num_classes: int, pretrained: bool = True) -> nn.Module:
    model = models.efficientnet_b0(pretrained=pretrained)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model
