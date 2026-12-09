# 004 — Observing Object State Detection Using Vision Transformers and LiDAR

> **Reconstruction note:** The logged activity is historical; specific model checkpoints, code, configurations and procedures below are reconstructed examples. Actual hardware, results and original code remain unverified. The examples have not been executed against the original footage or hardware.
> 

**Date:** September 23, 2026 3:00 PM

**Duration:** 2 hours · Week 2 · Applied perception research

## Objective

During my second mentorship meeting, I shadowed ongoing research involving the detection of valve states using vision transformers and LiDAR-generated point clouds. The system was being tested on an experimental apparatus.

Although valve state detection is a different application from FRC game piece detection, both involve a robot extracting meaningful information about physical objects from sensor data.

This provided an opportunity to investigate how machine learning perception systems extend beyond simply recognizing the presence of an object.

## Understanding different levels of robotic perception

Identifying an object in an image is only one part of understanding an environment. Depending on the application, a robot may also need to determine the object's position, orientation, physical state, or accessibility.

| Perception task | Valve application | FRC application |
| --- | --- | --- |
| Classification | Identify a valve | Identify a game piece |
| Localization | Locate the valve | Locate the game piece |
| Segmentation | Separate the valve from its surroundings | Isolate the game piece |
| State detection | Determine whether the valve is open or closed | Determine a piece's orientation or condition |
| Spatial perception | Establish the valve's 3D position | Estimate game piece distance |

This distinction is important because an image classification model could correctly identify that a game piece is present without providing sufficient information for the robot to collect it.

## Understanding LiDAR and point clouds

A conventional RGB camera represents the surrounding environment as a two-dimensional array of pixels. Although this provides color and texture information, it does not directly measure the distance between the camera and an object.

LiDAR measures distance using emitted light and returning signals. These measurements can be assembled into a point cloud, which represents spatial locations in three dimensions.

An individual point may be represented as:

$$
P_i=(x_i,y_i,z_i)
$$

Some sensors also provide additional attributes, such as intensity.

Combining visual recognition with three-dimensional measurements can allow a robot to associate a recognized object with a physical position.

A conceptual sensor-fusion architecture is shown below. It illustrates a possible application of the technologies observed during mentorship, not the laboratory's verified implementation.

```mermaid
flowchart TD
    A[RGB camera] --> C[Vision transformer]
    B[LiDAR sensor] --> D[3D point cloud]
    C --> E[Object region or state]
    D --> F[Spatial measurements]
    E --> G[Coordinate alignment]
    F --> G
    G --> H[Object position and state]
    H --> I[Robot decision-making]
```

## Application to the FRC game piece detection project

The valve detection experiment suggested that game piece detection should be structured as a modular system rather than an isolated image recognition program.

The initial model could identify game pieces and produce bounding boxes. Additional processing could later convert the bounding boxes into information useful for autonomous navigation.

A bounding box can be represented using four coordinates:

$$
B=(x_{\min},y_{\min},x_{\max},y_{\max})
$$

The object's approximate image center is:

$$
c_x=\frac{x_{\min}+x_{\max}}{2}
$$

$$
c_y=\frac{y_{\min}+y_{\max}}{2}
$$

If the camera has been calibrated, the horizontal angular displacement of the object can be approximated using:

$$
\theta=\tan^{-1}\left(\frac{c_x-p_x}{f_x}\right)
$$

Where:

- $c_x$ is the detected object's horizontal image center.
- $p_x$ is the calibrated principal point of the camera.
- $f_x$ is the focal length expressed in pixels.
- $\theta$ is the estimated horizontal angle relative to the camera's optical axis.

This information could eventually allow an FRC robot to turn toward a detected game piece.

## Reproducing the relevant engineering concept

The following Python function illustrates how a future detection model's bounding box can be converted into a camera-relative horizontal angle.

```python
import math

def bounding_box_to_angle(box, fx, principal_x):

    x1, y1, x2, y2 = box

    center_x = (x1 + x2) / 2

    offset = center_x - principal_x

    angle = math.atan2(offset, fx)

    return math.degrees(angle)
```

An illustrative test configuration:

```python
box = [400, 200, 500, 320]

angle = bounding_box_to_angle(
    box,
    fx=600,
    principal_x=320
)

print(angle)
```

This produces an angle of approximately 12.2 degrees to the right under the assumed camera parameters.

The focal length and principal point are example values. An actual implementation would obtain these values through camera calibration and account for lens distortion and the camera's mounting orientation.

## Design decision — Separating detection from localization

For the first version of the FRC game piece detection system, a conventional RGB camera is sufficient to begin researching and training a detector.

LiDAR integration would introduce additional requirements, including sensor acquisition, point cloud processing, calibration between sensors, synchronization, physical mounting, and computational overhead.

The more manageable development approach would be to first establish reliable two-dimensional detection, then investigate more advanced spatial perception methods if necessary.

A proposed modular software structure is:

```
Perception system
├── Camera interface
├── Image preprocessing
├── Object detection model
├── Detection postprocessing
├── Spatial localization
└── Robot communication
```

Each component can be developed and evaluated separately. This also makes it possible to replace the underlying detection model without rewriting the entire perception system.

## Reflection and next steps

The mentorship session reinforced the importance of distinguishing object recognition from actionable robotic perception.

A model that simply produces a correct classification may not be sufficient for a robot attempting to interact with physical objects. The perception system should eventually generate structured information about the objects it identifies.

For the next stage of development, the focus remained on image-based detection. However, the eventual model output should be designed so that it could support additional spatial calculations and autonomous control.

**Original activity reference:** 260921 Activity Log.pdf, page 1, Wednesday: shadowing valve state detection experiments using vision transformers and LiDAR point clouds.