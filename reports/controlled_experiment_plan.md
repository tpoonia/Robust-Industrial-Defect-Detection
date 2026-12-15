# Controlled A/B lighting experiment

`src/evaluation/compare_models.py` evaluates Model A and Model B against the same sorted official Bottle test files. For each image and condition, one photometric transformation is created using a deterministic seed derived from image index and global seed, then the same transformed image is evaluated by both models. Pixel masks remain unchanged because transforms are photometric only and are resized to model resolution with nearest-neighbor interpolation.

Conditions: clean; 10%, 25%, and 50% brightness reduction; increased brightness; high exposure/clipping; randomized gamma; reduced contrast; soft shadow; uneven illumination; and combined random lighting. Each checkpoint supplies its own fixed threshold calibrated from held-out normal training images. Test labels are never used to choose the threshold.

For each model/condition, outputs include image AUROC, pixel AUROC, PRO area to 30% FPR, image/pixel precision, recall, and F1, plus confusion matrices. Stratified bootstrap confidence intervals are computed for image AUROC. CSV and JSON results include the exact condition and test count. The evaluation writes nothing until both model checkpoints and the official dataset are available.
