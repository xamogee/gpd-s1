import platform, sys
import torch, torchvision, cv2, ultralytics


def main():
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


if __name__ == "__main__":
    main()
