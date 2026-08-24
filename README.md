# Pascal VOC 2012 Semantic Segmentation

This project trains and runs a lightweight semantic segmentation model based on `MobileNetV3` for the Pascal VOC 2012 dataset.

The repository currently includes:

- `pascal.ipynb` for training, evaluation, and experiment workflow
- `inference.py` for batch inference on a folder of images
- `config.json` for default runtime and model settings
- `MobileNetV3_sample.pth` as a sample trained checkpoint
- `InputImages/` and `OutputSegmentation/` as example input and output folders

## Model Summary

- Backbone: `MobileNetV3`
- Task: semantic segmentation
- Dataset used in the notebook: Pascal VOC 2012
- Default number of classes: `21`
- Inference output: binary mask image per input image

The inference script converts the predicted segmentation into a binary foreground mask where background is `0` and foreground is `255`.

## Project Structure

```text
.
|-- config.json
|-- inference.py
|-- MobileNetV3_sample.pth
|-- pascal.ipynb
|-- Input/
|-- InputImages/
`-- OutputSegmentation/
```

## Requirements

Install the Python packages used by the inference script:

```bash
pip install torch torchvision pillow numpy
```

The notebook uses additional training and evaluation packages such as:

```bash
pip install matplotlib albumentations scikit-learn optuna thop
```

## Configuration

`config.json` provides default values used by `inference.py` when available:

```json
{
  "image_size": 300,
  "batch_size": 16,
  "num_epochs": 50,
  "learning_rate": 0.001,
  "weight_decay": 1e-4,
  "num_workers": 4,
  "num_classes": 21,
  "model_save_path": "best_model.pth",
  "random_seed": 42
}
```

For inference, the main fields that matter are `image_size` and `num_classes`.

## Running Inference

Use the script on any folder containing supported image files:

```bash
python inference.py --in_dir InputImages --out_dir OutputSegmentation
```

You can also override the checkpoint, backbone variant, image size, class count, or device:

```bash
python inference.py ^
  --in_dir InputImages ^
  --out_dir OutputSegmentation ^
  --checkpoint MobileNetV3_sample.pth ^
  --variant small ^
  --image_size 300 ^
  --num_classes 21 ^
  --device cuda
```

Supported input formats include:

- `.bmp`
- `.jpeg`
- `.jpg`
- `.png`
- `.tif`
- `.tiff`
- `.webp`

## Training Workflow

Open `pascal.ipynb` to:

- prepare the Pascal VOC 2012 dataset
- configure augmentation and dataloaders
- train the MobileNetV3 segmentation model
- evaluate Dice score and computational cost
- save and reload checkpoints

The notebook is the main training entry point in this repository.

## Output

For each input image, the inference script:

1. resizes the image to the configured inference size
2. runs the segmentation model
3. converts the prediction into a binary mask
4. resizes the mask back to the original image size
5. saves the result using the original filename

Example:

- input: `InputImages/2008_004212.jpg`
- output: `OutputSegmentation/2008_004212.jpg`

## Notes

- If `--device` is not provided, the script uses `cuda` when available, otherwise `cpu`.
- The default checkpoint path is `MobileNetV3_sample.pth`.
- The inference script expects a checkpoint compatible with the `MobileNetV3Seg` architecture defined in `inference.py`.
