# Limitations

- This empirical study covers one MVTec category, one test split, and one training seed. It does not establish robustness across factories, cameras, materials, defect types, or lighting spectra.
- The memory coreset is deterministic random sampling, a compute-bounded PatchCore-style variant rather than canonical greedy k-center selection.
- Bootstrap intervals quantify resampling uncertainty on these test images, not variation across training seeds or production environments.
- Photometric transforms approximate illumination changes but do not model full camera response, color temperature, material reflectance, specular physics, geometry-dependent shadows, or camera motion.
- MPS was built but unavailable in this runtime; reported training and inference durations are CPU measurements.
- Pixel precision is modest at the fixed normal-calibrated threshold; anomaly maps favor high recall and may mark extra normal pixels.
- The conveyor graphic/motion is a UI simulation. It displays genuine MVTec images and actual checkpoint inference, but is not a physical factory digital twin.
- Streamlit AppTest verified the dashboard's actual inference and major controls. The execution sandbox prevented opening a browser-facing local server socket, so browser launch remains to be confirmed in a normal local terminal.
