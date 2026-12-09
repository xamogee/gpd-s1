import torch
from torch import nn


class TwoHeadDemo(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.cls = nn.Linear(16, 2)
        self.box = nn.Linear(16, 4)

    def forward(self, x):
        f = self.backbone(x)
        return self.cls(f), self.box(f).sigmoid()


def main():
    m = TwoHeadDemo()
    x = torch.rand(2, 3, 64, 64)
    classes = torch.tensor([1, 0])
    boxes = torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.0, 0.0, 0.0, 0.0]])
    logits, pred_boxes = m(x)
    loss_cls = nn.CrossEntropyLoss()(logits, classes)
    positive = classes == 1
    loss_box = nn.SmoothL1Loss()(pred_boxes[positive], boxes[positive])
    loss = loss_cls + loss_box
    loss.backward()
    print("Classification loss:", loss_cls.item())
    print("Box loss:", loss_box.item())
    print("Shared gradient:", m.backbone[0].weight.grad.norm().item())


if __name__ == "__main__":
    main()
