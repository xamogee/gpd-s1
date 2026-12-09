# 008 — Updating Dependencies and Experimenting with Multiheaded Detection Models

> **Reconstruction note:** The activity is supported by the mentorship log; the exact architecture, commands, package versions, dataset, hardware and measured outcomes are not documented. The following is a reproducible reference implementation, not a claim that these exact steps or results occurred. Run the code and attach original evidence where available.
> 

**Date:** October 14, 2026

**Duration:** 2 hours · Week of October 12 · Mentorship / architecture experimentation

## Objective

During this session I worked on updating packages and experimenting with multiheaded detection models. A detector needs to answer at least two different questions for every candidate object: what is it, and where is it? A common design is to share image features and then specialize prediction branches for classification and bounding-box regression.

The term multiheaded is not defined further in the original log. It could also refer to separate tasks such as segmentation or depth. The implementation below uses classification and box-regression branches in a lightweight detector as an illustrative minimum, without assuming the original model was YOLO or that it had a depth head.

## 1 — Record and isolate the dependency environment

Updating every package in place creates a risk that previously functioning DINO/SAM scripts will break. Preserve the old environment from Entry 002 and make a separate desktop training environment.

```bash
python -m pip freeze > requirements_before.txt
python --version
python -m pip check
python -m venv .venv-detector
source .venv-detector/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision
python -m pip install ultralytics opencv-python pyyaml
python -m pip check
python -m pip freeze > detector_requirements.txt
```

Use the appropriate PyTorch wheel for the desktop operating system and GPU. Windows activation is .venv-detector\Scripts\[Activate.ps](http://Activate.ps)1. These commands are not intended for the Jetson Nano; its supported runtime will be evaluated separately.

Create `check_env.py`:

```python
import platform, sys
import torch, torchvision, cv2, ultralytics

print("Python", sys.version)
print("Platform", platform.platform())
print("Torch", torch.__version__)
print("Torchvision", torchvision.__version__)
print("CUDA build", torch.version.cuda)
print("CUDA available", torch.cuda.is_available())
print("OpenCV", cv2.__version__)
print("Ultralytics", ultralytics.__version__)

if torch.cuda.is_available():
    print("GPU", torch.cuda.get_device_name(0))
    x = torch.ones((2, 2), device="cuda")
    print("GPU test", (x @ x).cpu())
```

```bash
python check_env.py
```

| Symptom | Diagnostic action |
| --- | --- |
| ImportError / missing shared library | Identify the failing package, interpreter and wheel architecture |
| Torch CUDA unavailable | Inspect driver, build and supported GPU |
| Torchvision operator missing | Verify torch/torchvision compatibility |
| OpenCV import failure | Verify system libraries and whether another OpenCV build conflicts |
| pip check conflict | Pin a compatible set, do not blindly upgrade all packages |

## 2 — Understand the shared backbone and independent heads

```mermaid
flowchart TD
    A[RGB camera image] --> B[Shared backbone]
    B --> C[Multiscale features / neck]
    C --> D[Classification branch]
    C --> E[Bounding-box regression branch]
    D --> F[Decode scores and boxes]
    E --> F
    F --> G[Filter / non-max suppression]
```

A shared backbone extracts the image representations once. The classification and regression branches then use these representations to learn different outputs. Separating their final computations permits each branch to specialize, instead of requiring one undifferentiated output tensor to learn every task in the same way.

Detection at different feature-map resolutions can help with game pieces that occupy vastly different areas of the image. For a typical 640-pixel input and strides 8, 16 and 32, feature maps have 80×80, 40×40 and 20×20 locations respectively. These are illustrative architectural dimensions.

## 3 — Inspect a real detector

The following is a runnable architecture inspection on a desktop environment. It loads a pretrained general-purpose checkpoint; this is not yet a game-piece detector.

```python
# inspect_detector.py
import torch
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
net = model.model
net.eval()
head = net.model[-1]

print("Head type:", type(head).__name__)
print("Head structure:", head)
print("Number of classes:", getattr(head,"nc",None))
print("Strides:", getattr(head,"stride",None))
print("Total parameters:", sum(p.numel() for p in net.parameters()))

hooks = []
def report(name):
    def hook(module, inp, out):
        if isinstance(out, torch.Tensor):
            print(name, tuple(out.shape))
    return hook

for branch in ("cv2","cv3"):
    if hasattr(head,branch):
        for i,layer in enumerate(getattr(head,branch)):
            hooks.append(layer.register_forward_hook(report(f"{branch}[{i}]")))
with torch.inference_mode():
    net(torch.zeros(1,3,640,640))
for h in hooks:
    h.remove()
```

```bash
python inspect_detector.py
```

In YOLOv8 implementations the cv2/cv3 names refer to regression/classification submodules, but these internal names may change with package versions. Inspect the module rather than assuming they exist. The dummy input confirms tensor compatibility, not detection accuracy.

## 4 — Demonstrate separate gradient paths

A minimal synthetic network illustrates why the heads are separate. This demonstration is educational, not an object detector: it predicts one class and four normalized coordinates from a synthetic sample.

```python
import torch
from torch import nn

class TwoHeadDemo(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3,16,3,padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten()
        )
        self.cls = nn.Linear(16,2)
        self.box = nn.Linear(16,4)

    def forward(self,x):
        f = self.backbone(x)
        return self.cls(f), self.box(f).sigmoid()

m = TwoHeadDemo()
x = torch.rand(2,3,64,64)
classes = torch.tensor([1,0])
boxes = torch.tensor([[.5,.5,.2,.2],[0.,0.,0.,0.]])
logits,pred_boxes = m(x)
loss_cls = nn.CrossEntropyLoss()(logits,classes)
positive = classes == 1
loss_box = nn.SmoothL1Loss()(pred_boxes[positive],boxes[positive])
loss = loss_cls + loss_box
loss.backward()
print("Classification loss:",loss_cls.item())
print("Box loss:",loss_box.item())
print("Shared gradient:",m.backbone[0].weight.grad.norm().item())
```

The classification and regression losses both update the shared backbone. Regression is masked to positive examples because an empty scene has no meaningful game-piece box. Real detectors use assignment and richer regression losses. The synthetic example only validates this design principle.

## 5 — Plan experiments and exit criteria

Before training, confirm the environment imports successfully, the chosen architecture executes a forward pass, the dataset audit from Entry 007 passes, and a prediction can be returned in a consistent format. Do not assume a pretrained COCO checkpoint recognizes the intended game piece class.

Record the versions, head configuration and any actual error messages. If experimenting with an extra depth or segmentation head, require suitable annotations or another justified supervision source and measure its added latency separately.

## Reflection

The architecture experiment connects the initial foundation-model exploration to a dedicated detection model. Sharing computation between task branches is promising, but the project still needs data and controlled evaluation to determine whether the architecture is useful on FRC hardware.

**Evidence to attach:** package list before/after updates, environment check, printed head structure, tensor shapes, original errors and fixes.

**Original activity reference:** 261019 Activity Log.pdf, page 1, week of 10/12, Wednesday 10/14: updating packages, experimenting with multiheaded detection models (2 mentorship hours).