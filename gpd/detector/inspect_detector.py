import torch
from ultralytics import YOLO


def report(name):
    def hook(module, inp, out):
        if isinstance(out, torch.Tensor):
            print(name, tuple(out.shape))

    return hook


def main():
    model = YOLO("yolov8n.pt")
    net = model.model
    net.eval()
    head = net.model[-1]

    print("Head type:", type(head).__name__)
    print("Head structure:", head)
    print("Number of classes:", getattr(head, "nc", None))
    print("Strides:", getattr(head, "stride", None))
    print("Total parameters:", sum(p.numel() for p in net.parameters()))

    hooks = []

    for branch in ("cv2", "cv3"):
        if hasattr(head, branch):
            for i, layer in enumerate(getattr(head, branch)):
                hooks.append(layer.register_forward_hook(report(f"{branch}[{i}]")))
    with torch.inference_mode():
        net(torch.zeros(1, 3, 640, 640))
    for h in hooks:
        h.remove()


if __name__ == "__main__":
    main()
