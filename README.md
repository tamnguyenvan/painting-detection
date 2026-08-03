# Painting Segmentation — RF-DETR Seg Nano ONNX Inference

Run painting segmentation on images using a fine-tuned
**RF-DETR Seg Nano** ONNX model.

## Setup

```bash
# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install onnxruntime pillow numpy
```

## Run inference

```bash
python infer_onnx.py
```

By default it reads images from `./rfdetr_dataset/valid/images/` and writes
overlays to `./inference_results/`.

### Options

```
--model   PATH     Path to ONNX model     (default: ./rfdetr-seg-nano.onnx)
--images  PATH     Directory of images    (default: ./rfdetr_dataset/valid/images)
--output  PATH     Output directory       (default: ./inference_results)
--conf    FLOAT    Confidence threshold   (default: 0.5)
```

### Examples

```bash
# Run on a custom folder with lower threshold
python infer_onnx.py --images ./my_photos --conf 0.3 --output ./my_results

# Use a different model
python infer_onnx.py --model ./rfdetr-seg-nano.onnx
```

## Output

Each image is saved as `<name>_overlay.png` with a semi-transparent red mask
over detected paintings.

## Model

`rfdetr-seg-nano.onnx` — RF-DETR Seg Nano fine-tuned on a painting dataset
(1 class: *painting*), exported to ONNX at 312×312 resolution.

Download from Modal volume if not present:

```bash
modal volume get painting-results rfdetr_output/onnx/inference_model.onnx .
mv inference_model.onnx rfdetr-seg-nano.onnx
```
