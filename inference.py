import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


IMAGE_EXTENSIONS = {
    ".bmp",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
if hasattr(Image, "Resampling"):
    BILINEAR = Image.Resampling.BILINEAR
    NEAREST = Image.Resampling.NEAREST
else:
    BILINEAR = Image.BILINEAR
    NEAREST = Image.NEAREST


class MobileNetV3Seg(nn.Module):
    def __init__(self, num_classes: int = 21, variant: str = "small"):
        super().__init__()

        if variant == "small":
            backbone = models.mobilenet_v3_small(weights=None)
        elif variant == "large":
            backbone = models.mobilenet_v3_large(weights=None)
        else:
            raise ValueError("variant must be either 'small' or 'large'")

        self.backbone = backbone.features
        in_channels = backbone.classifier[0].in_features
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=0.2),
            nn.Conv2d(256, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        logits = self.head(features)
        return F.interpolate(
            logits,
            size=x.shape[2:],
            mode="bilinear",
            align_corners=False,
        )


def parse_args() -> argparse.Namespace:
    defaults = load_config_defaults()
    parser = argparse.ArgumentParser(
        description="Run segmentation inference and save binary masks.",
    )
    parser.add_argument("--in_dir", required=True, type=Path, help="Input image folder.")
    parser.add_argument("--out_dir", required=True, type=Path, help="Output mask folder.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("MobileNetV3_sample.pth"),
        help="Path to the trained .pth checkpoint.",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=defaults["image_size"],
        help="Inference resize used before feeding the model.",
    )
    parser.add_argument(
        "--num_classes",
        type=int,
        default=defaults["num_classes"],
        help="Number of model output classes.",
    )
    parser.add_argument(
        "--variant",
        choices=("small", "large"),
        default="small",
        help="MobileNetV3 backbone variant used in training.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device override, for example cuda or cpu.",
    )
    return parser.parse_args()


def load_config_defaults() -> Dict[str, int]:
    config_path = Path("config.json")
    defaults = {"image_size": 300, "num_classes": 21}
    if not config_path.exists():
        return defaults

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    defaults["image_size"] = int(config.get("image_size", defaults["image_size"]))
    defaults["num_classes"] = int(config.get("num_classes", defaults["num_classes"]))
    return defaults


def resolve_device(device_arg: Optional[str]) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def unwrap_model_output(outputs):
    if isinstance(outputs, dict):
        return outputs.get("out", next(iter(outputs.values())))
    return outputs


def load_checkpoint(model: nn.Module, checkpoint_path: Path, device: torch.device) -> None:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    cleaned_state_dict = {}
    for key, value in checkpoint.items():
        cleaned_key = key.replace("module.", "", 1) if key.startswith("module.") else key
        cleaned_state_dict[cleaned_key] = value

    model.load_state_dict(cleaned_state_dict)


def list_images(in_dir: Path) -> List[Path]:
    if not in_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {in_dir}")
    if not in_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {in_dir}")

    image_paths = [
        path
        for path in sorted(in_dir.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not image_paths:
        raise FileNotFoundError(f"No supported images found in: {in_dir}")
    return image_paths


def preprocess_image(image: Image.Image, image_size: int) -> torch.Tensor:
    resized = image.resize((image_size, image_size), BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    tensor = (tensor - MEAN) / STD
    return tensor.unsqueeze(0)


def logits_to_binary_mask(logits: torch.Tensor) -> np.ndarray:
    logits = unwrap_model_output(logits)

    if logits.ndim == 4:
        logits = logits[0]

    if logits.ndim == 2:
        binary_mask = logits > 0
    elif logits.ndim == 3 and logits.shape[0] == 1:
        probs = torch.sigmoid(logits[0])
        binary_mask = probs > 0.5
    elif logits.ndim == 3:
        class_map = logits.argmax(dim=0)
        binary_mask = class_map != 0
    else:
        raise ValueError(f"Unexpected model output shape: {tuple(logits.shape)}")

    return binary_mask.to(torch.uint8).cpu().numpy() * 255


def save_mask(mask: np.ndarray, original_size: Tuple[int, int], output_path: Path) -> None:
    mask_image = Image.fromarray(mask, mode="L")
    mask_image = mask_image.resize(original_size, NEAREST)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mask_image.save(output_path)


def run_inference(
    model: nn.Module,
    image_paths: Iterable[Path],
    out_dir: Path,
    image_size: int,
    device: torch.device,
) -> None:
    model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for image_path in image_paths:
            with Image.open(image_path) as image_file:
                image = image_file.convert("RGB")
                original_size = image.size
                inputs = preprocess_image(image, image_size).to(device)
            logits = model(inputs)
            mask = logits_to_binary_mask(logits)
            save_mask(mask, original_size, out_dir / image_path.name)
            print(f"Saved {out_dir / image_path.name}")


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    model = MobileNetV3Seg(
        num_classes=args.num_classes,
        variant=args.variant,
    ).to(device)
    load_checkpoint(model, args.checkpoint, device)

    image_paths = list_images(args.in_dir)
    run_inference(
        model=model,
        image_paths=image_paths,
        out_dir=args.out_dir,
        image_size=args.image_size,
        device=device,
    )


if __name__ == "__main__":
    main()
