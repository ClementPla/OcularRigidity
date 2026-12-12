"""Named model configurations for the choroid segmentation sweep.

Only the MiT encoders keep the feature pyramid the registration regressor is built on.
"""

# preset -> train.py options (argparse dest names)
MODELS: dict[str, dict] = {
    "segformer_mit_b1": {"arch": "segformer", "encoder": "mit_b1"},
    "segformer_mit_b2": {"arch": "segformer", "encoder": "mit_b2"},
    "segformer_mit_b3": {"arch": "segformer", "encoder": "mit_b3"},
    "unet_mit_b2": {"arch": "unet", "encoder": "mit_b2"},
    "fpn_mit_b2": {"arch": "fpn", "encoder": "mit_b2"},
    "upernet_mit_b2": {"arch": "upernet", "encoder": "mit_b2"},
    "unet_convnext_t": {"arch": "unet", "encoder": "tu-convnext_tiny"},
    "upernet_convnext_t": {"arch": "upernet", "encoder": "tu-convnext_tiny"},
    # Same models, DINOv3 weights (distilled ConvNeXt-T) instead of ImageNet ones
    "unet_convnext_t_dinov3": {"arch": "unet", "encoder": "tu-convnext_tiny.dinov3_lvd1689m"},
    "upernet_convnext_t_dinov3": {"arch": "upernet", "encoder": "tu-convnext_tiny.dinov3_lvd1689m"},
    "unet_resnet34": {"arch": "unet", "encoder": "resnet34"},
    # DeepGPET's architecture
    "unet_mobilenetv3": {"arch": "unet", "encoder": "tu-mobilenetv3_large_100"},
    "unet_se_resnext50": {"arch": "unet", "encoder": "se_resnext50_32x4d"},
    "unet_effnet_b4": {"arch": "unet", "encoder": "efficientnet-b4"},
    # The nested decoder is memory hungry at 1024x768: same effective batch
    "unetpp_effnet_b4": {
        "arch": "unetplusplus",
        "encoder": "efficientnet-b4",
        "batch_size": 4,
        "accumulate": 2,
    },
}


def registration_ok(encoder: str) -> bool:
    """Whether the registration regressor can sit on this encoder unchanged."""
    return encoder in {f"mit_b{i}" for i in range(1, 6)}
