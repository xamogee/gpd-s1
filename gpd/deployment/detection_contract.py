import math


def validate_detection(det, width, height):
    x1, y1, x2, y2 = map(float, det["xyxy"])
    c = float(det["confidence"])
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2, c)):
        return False
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        return False
    if not (0 <= c <= 1):
        return False
    return det["class_id"] == 0


def center(det):
    x1, y1, x2, y2 = det["xyxy"]
    return (x1 + x2) / 2, (y1 + y2) / 2


if __name__ == "__main__":
    d = {"class_id": 0, "confidence": 0.82, "xyxy": [400, 300, 600, 500]}
    assert validate_detection(d, 1280, 720)
    assert center(d) == (500.0, 400.0)
    assert not validate_detection({**d, "confidence": 1.2}, 1280, 720)
