# 001 — Introduction to Vision Transformers and Robotic Perception

> **Reconstruction note:** The logged activity is historical; the specific model checkpoints, code, configurations and procedures below are reconstructed examples. Actual hardware, results and original code remain unverified. The examples have not been executed against the original footage or hardware.
> 

**Date:** September 16, 2026 3:00 PM

**Duration:** 2 hours · Week 1 · Research and problem definition

## Background and objective

During my first mentorship meeting, I toured the robotics laboratory and was introduced to several ongoing robotics projects, including a quadrupedal robot and its associated perception and inverse kinematics systems. A particularly interesting portion of the meeting concerned the application of vision transformers, specifically DINO and Segment Anything (SAM), to robotic perception.

This introduced a potential application of machine learning within FIRST Robotics Competition (FRC). Rather than relying exclusively on conventional computer vision techniques such as color thresholding and contour detection, a robot could use a learned representation of its surroundings to identify and localize game pieces.

Traditional color-based detection is relatively computationally inexpensive, but it introduces several limitations. Changes in exposure, field lighting, shadows, camera angle, and background objects can all cause a threshold-based algorithm to produce inaccurate detections. A machine learning model could potentially learn more meaningful characteristics of an object, including its shape, texture, and structural features.

**Can a machine learning-based computer vision system reliably identify FRC game pieces while operating within the computational and latency constraints of a competition robot?**

## Understanding the available technologies

| Technology | Function | Potential FRC application |
| --- | --- | --- |
| Conventional OpenCV | Pixel-based image processing | Color and contour detection |
| DINO / DINOv2 | Learned visual feature extraction | Recognizing visually similar objects |
| Segment Anything | Prompt-based image segmentation | Isolating individual game pieces |
| Object detection model | Object classification and localization | Real-time game piece detection |
| Inverse kinematics | Determining joint configurations | Manipulating detected objects |

An important distinction is that DINOv2 is not inherently a complete object detector. It provides visual feature representations that can be used by downstream computer vision algorithms. Similarly, SAM can generate object masks but does not independently establish that a segmented object belongs to a particular FRC game piece class.

## Understanding vision transformers

A vision transformer converts an input image into smaller patches, embeds those patches into vectors, and processes their relationships using transformer attention mechanisms.

For example, a 224 × 224 image processed with a patch size of 14 × 14 produces:

$$
N=\frac{224}{14}\times\frac{224}{14}=256
$$

Each patch contains information about a particular region of the image. The transformer learns relationships between these regions, allowing the extracted features to contain contextual information rather than simply representing individual pixel values.

This is relevant to FRC because game pieces may be partially obstructed by robots or other game pieces. A useful visual representation should retain recognizable object characteristics even when the entire object is not visible.

## Proposed system architecture

```mermaid
flowchart TD
    A[Robot camera or recorded footage] --> B[Image preprocessing]
    B --> C[Vision model]
    C --> D[Object localization]
    D --> E[Confidence filtering]
    E --> F[Game piece coordinates]
    F --> G[Robot control or scouting software]
```

The initial product would focus on perception rather than autonomous manipulation. Once reliable detections were available, their coordinates could eventually be communicated to the robot's control system.

## Preliminary engineering requirements

The following are proposed design targets, rather than established project specifications.

| Requirement | Initial design target |
| --- | --- |
| Input | RGB camera image or recorded FRC footage |
| Output | Game piece class, location, and confidence |
| Detection capability | Multiple game pieces in one image |
| Robustness | Variable lighting, distance, angle, and occlusion |
| Initial inference target | At least 10 FPS for responsive detection |
| Preferred inference target | 20–30 FPS |
| Deployment | Potentially an onboard coprocessor |
| Connectivity | Preferably independent of internet access during operation |

The frame rate requirements are provisional. The appropriate update frequency will ultimately depend on the robot's movement speed and how the detections are used.

## Reflection and next steps

The mentorship meeting provided a foundation for understanding the separation between robotic perception and robotic control. A robot cannot reliably interact with an object without first establishing information about its presence and position.

My next step was to obtain pretrained DINO and SAM models and investigate their practical capabilities without immediately committing to a custom training process. This would establish a baseline for determining whether large pretrained models were practical for FRC or whether a smaller, task-specific model would be required.

**Original activity reference:** 260914 Mentorship Log.pdf, page 1, Wednesday: robotics lab tour, DINO, SAM, and inverse kinematics.

**Technical references:** [DINOv2](https://github.com/facebookresearch/dinov2) · [Segment Anything](https://github.com/facebookresearch/segment-anything).