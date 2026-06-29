# MFC-YOLO: Multi-directional Feature Collaboration for Small Industrial Defect Detection

Official PyTorch implementation of **MFC-YOLO**.

> **MFC-YOLO** introduces a Multi-directional Feature Collaboration (MFC) module that extracts rich defect features from height, width, and channel dimensions, combined with a feature smoothing strategy using exponential weighting to balance multi-branch contributions.

## Model Architecture

```
                    ┌─────────────────────┐
                    │   YOLOv5 Backbone   │
                    │  (CSPDarknet + SPPF) │
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │    PANet Neck       │
                    │  (FPN + PAN fusion) │
                    └──────────┬──────────┘
                               │
              ┌────────────────┼────────────────┐
              │                │                │
         ┌────▼────┐     ┌────▼────┐     ┌────▼────┐
         │  MFC    │     │  MFC    │     │  MFC    │
         │ (P3/8)  │     │ (P4/16) │     │ (P5/32) │
         └────┬────┘     └────┬────┘     └────┬────┘
              │                │                │
              └────────────────┼────────────────┘
                               │
                    ┌──────────▼──────────┐
                    │   Detection Head    │
                    └─────────────────────┘
```

## Key Modules

| Module | Description | Location |
|--------|-------------|----------|
| **MFC** | Multi-directional Feature Collaboration | `models/common.py` |
| **MFC_MaxPool** | MFC with max pooling (ablation) | `models/common.py` |
| **SE** | Squeeze-and-Excitation (baseline) | `models/common.py` |
| **KSFA** | Kernel Spatial Feature Attention (baseline) | `models/common.py` |

## Installation

```bash
# Clone
git clone https://github.com/yourname/MFCYOLO.git
cd MFCYOLO

# Install requirements
pip install -r requirements.txt
```

## Training

```bash
# NEU-DET (224×224)
python train.py --data data/neu.yaml --cfg models/paper/MFC_neu.yaml --imgsz 224 --batch-size 64 --epochs 700 --name MFC_neu --weights ''

# DeepPCB (640×640)
python train.py --data data/deeppcb.yaml --cfg models/paper/MFC_pcb.yaml --imgsz 640 --batch-size 32 --epochs 700 --name MFC_pcb --weights ''

# Oil Seal (1344×1344)
python train.py --data data/547.yaml --cfg models/paper/MFC_547.yaml --imgsz 1344 --batch-size 8 --epochs 700 --name MFC_547 --weights ''

# O-ring (2048×2048)
python train.py --data data/599.yaml --cfg models/paper/MFC_599.yaml --imgsz 2048 --batch-size 4 --epochs 700 --name MFC_599 --weights ''
```

## Ablation Experiments

Replace MFC module with other methods for comparison:

```bash
# SE baseline
python train.py --data data/neu.yaml --cfg models/paper/yolov5s-SE_neu.yaml --imgsz 224 --batch-size 64 --epochs 700 --name SE_neu --weights ''

# KSFA baseline
python train.py --data data/neu.yaml --cfg models/paper/yolov5s-KSFA_neu.yaml --imgsz 224 --batch-size 64 --epochs 700 --name KSFA_neu --weights ''

# MaxPool ablation
python train.py --data data/neu.yaml --cfg models/paper/MFC_MaxPool_neu.yaml --imgsz 224 --batch-size 64 --epochs 700 --name MFC_MaxPool_neu --weights ''
```

## Evaluation

```bash
python val.py --data data/neu.yaml --weights runs/train/xxx/weights/best.pt --imgsz 224 --batch 1
```

## Citation

If you use MFC-YOLO in your research, please cite:

```bibtex
@article{mfcyolo2025,
  title={MFC-YOLO: Multi-directional Feature Collaboration for Improving Small Industrial Defect Detection Performance},
  author={...},
  journal={...},
  year={2025}
}
```

## License

AGPL-3.0 License (inherited from YOLOv5)

## Acknowledgments

This project is built upon [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5).
