import math


def bounding_box_to_angle(box, fx, principal_x):
    x1, y1, x2, y2 = box

    center_x = (x1 + x2) / 2

    offset = center_x - principal_x

    angle = math.atan2(offset, fx)

    return math.degrees(angle)


if __name__ == "__main__":
    box = [400, 200, 500, 320]

    angle = bounding_box_to_angle(box, fx=600, principal_x=320)

    print(angle)
