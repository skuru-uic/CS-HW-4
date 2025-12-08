import torch

# Paths
IMAGENET_VAL_DIR = "../data/raw/imagenetv2-matched-frequency-format-val"
IMAGENETV2_DIR = IMAGENET_VAL_DIR

# Data / loader config
DEFAULT_BATCH_SIZE = 64
DEFAULT_NUM_WORKERS = 4

# Conformal config
DEFAULT_ALPHA = 0.10

# Models to evaluate
MODEL_NAMES = [
    "resnext101_32x8d",
    "resnet152",
    "resnet101",
    "resnet50",
    "resnet18",
    "densenet161",
    "vgg16",
    "inception_v3",
    "shufflenet_v2_x1_0",
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
