import onnx
import onnxruntime as ort


def main():
    p = "runs/gpd/baseline_001/weights/best.onnx"
    onnx.checker.check_model(onnx.load(p))
    s = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
    for x in s.get_inputs():
        print("Input", x.name, x.shape, x.type)
    for x in s.get_outputs():
        print("Output", x.name, x.shape, x.type)


if __name__ == "__main__":
    main()
