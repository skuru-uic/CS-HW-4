import torch
import torchvision.models as tv_models
from .config import DEVICE


def load_model(name: str, device=None) -> torch.nn.Module:
    """
    Load a pretrained ImageNet model by name.
    Returns the model in eval mode on the given device.
    """
    if device is None:
        device = DEVICE

    name = name.lower()

    if name == "resnext101_32x8d":
        m = tv_models.resnext101_32x8d(weights="IMAGENET1K_V1")
    elif name == "resnet152":
        m = tv_models.resnet152(weights="IMAGENET1K_V1")
    elif name == "resnet101":
        m = tv_models.resnet101(weights="IMAGENET1K_V1")
    elif name == "resnet50":
        m = tv_models.resnet50(weights="IMAGENET1K_V1")
    elif name == "resnet18":
        m = tv_models.resnet18(weights="IMAGENET1K_V1")
    elif name == "densenet161":
        m = tv_models.densenet161(weights="IMAGENET1K_V1")
    elif name == "vgg16":
        m = tv_models.vgg16(weights="IMAGENET1K_V1")
    elif name == "inception_v3":
        m = tv_models.inception_v3(weights="IMAGENET1K_V1", aux_logits=False)
    elif name == "shufflenet_v2_x1_0":
        m = tv_models.shufflenet_v2_x1_0(weights="IMAGENET1K_V1")
    else:
        raise ValueError(f"Unknown model name: {name}")

    m.eval()
    m.to(device)
    return m
