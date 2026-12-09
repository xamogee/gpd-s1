# 004 — Convert a bounding box to a horizontal bearing

1. Run `python -m gpd.vision.bounding_box_to_angle` with standard Python. The example box spans x = 400 to 500 pixels. With a focal length of 600 pixels and principal point at x = 320, the expected angle is about +12.2°.
2. Import the function with `from gpd.vision.bounding_box_to_angle import bounding_box_to_angle`, then call it with `(box, fx, principal_x)`. Supply the box as `[xmin, ymin, xmax, ymax]`. Use the horizontal focal length and principal point for the same calibrated image resolution. A positive result means the center lies to the camera's right.
3. Check a box centered on the principal point. Its bearing should be zero. A box the same distance to the left should give an angle of the opposite sign.

The observed LiDAR research provides context. The calculation reproduces only the image-plane bearing. Converting it into a robot-relative bearing requires camera mounting geometry and distortion calibration. [Conceptual sensor-fusion diagram](../diagrams/sensor_fusion.mmd)

[Source log 004](../../logs/004%20%E2%80%94%20Observing%20Object%20State%20Detection%20Using%20Visio%2042c2967ea97a8147b7dcf2ea00d3c22d.md)
