def main():
    from PIL import Image
    from gpd.vision.models import extract_features, DEVICE

    image = Image.open("data/images/sample.jpg")

    features = extract_features(image)

    print("Device:", DEVICE)
    print("Feature shape:", features.shape)
    print("Image embedding shape:", features[:, 0, :].shape)
    print("Patch features shape:", features[:, 1:, :].shape)


if __name__ == "__main__":
    main()
