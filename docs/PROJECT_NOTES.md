# Project notes

- The CNN definition in `src/models/waste_cnn.py` reproduces the notebook's four convolution blocks (3→32→64→128→256), BatchNorm, ReLU, MaxPool, AdaptiveAvgPool, Dropout(0.3), and Linear(256→9).
- Input preprocessing matches the notebook: resize 224×224 and ImageNet mean/std normalization. Training adds horizontal flip and ±15° rotation.
- The supplied best checkpoint is epoch 75 with validation loss 0.5815474229. The last checkpoint is epoch 83; best epoch remains 75.
- Previously reported held-out test accuracy: 78.26%. This is recorded historical output, not a newly reproduced evaluation in this package because dataset images are not included.
- Confidence/entropy rejection is a heuristic. A proper OOD evaluation needs a separate representative set of out-of-scope images and threshold calibration.
