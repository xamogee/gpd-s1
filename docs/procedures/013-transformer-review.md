# 013 — Check transformer feature stability

1. Activate the [DINOv2 environment](002-model-setup.md). Place a tightly cropped reference at `data/reference/game_piece.jpg` and run `python -m gpd.vision.feature_stability`. It prints cosine similarities between the original pooled patch embedding and the original, darkened, brightened, low-contrast and flipped views.
2. Repeat for distinct pieces and non-targets. Record the reference identity, transformation and score. These scores describe feature similarity. To assess localization, compare the [DINO/SAM candidate](005-reference-demo.md) and [supervised predictions](010-evaluate-detector.md) on the same independently labeled validation images using original-image boxes and a common IoU rule.
3. Run `python -m pip check` and `python -m gpd.deployment.detection_contract`. If the project is under Git, also inspect `git status`, `git diff` and `git diff --check`. Record the changes under review and how their effect was tested.
4. Preserve fixed desktop reference predictions for the edge comparison. Record the target board, OS, JetPack/L4T version, RAM, power mode and compatible runtimes before selecting an export. [Jetson procedure](014-jetson-inference.md)

[Source log 013](../../logs/013%20%E2%80%94%20Reviewing%20Vision%20Transformer%20Development%20wit%2042c2967ea97a81a482aafaa6aa046a30.md)
