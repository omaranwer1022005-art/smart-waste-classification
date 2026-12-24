# ♻️ Smart Waste Classification

A PyTorch-based computer vision application that classifies a waste image into one of nine RealWaste categories. The project includes a trained CNN checkpoint and a Streamlit web interface for interactive inference.

## Live application

The public Streamlit URL will be added here after deployment is completed and verified.

## Features

- Upload JPG, JPEG, PNG, and WEBP images.
- Predict one of nine waste categories.
- Display the top predicted category and confidence.
- Visualize probabilities for all nine classes.
- Run inference on CPU; no GPU is required by the hosted app.
- Cache the model between Streamlit reruns.
- Validate uploaded image files and enforce a 10 MB upload limit.

## Supported categories

Cardboard, Food Organics, Glass, Metal, Miscellaneous Trash, Paper, Plastic, Textile Trash, and Vegetation.

## Model

The application uses the existing custom CNN checkpoint at `models/best_model.pth`. Its architecture has four convolutional blocks (3 → 32 → 64 → 128 → 256 channels), batch normalization, ReLU, max pooling, adaptive average pooling, dropout, and a nine-class linear output layer.

The checkpoint is the original trained artifact (best epoch 75). The model is not retrained by the application. Input preprocessing resizes images to 224 × 224 and applies the ImageNet mean and standard deviation normalization used by the project.

### Previously reported evaluation

| Metric | Reported result |
|---|---:|
| Test accuracy | 78.26% |
| Weighted precision | 0.7865 |
| Weighted recall | 0.7826 |
| Weighted F1 | 0.7816 |
| Test loss | 0.5957 |

These are previously recorded project results. They have not been independently reproduced as part of cloud startup; the full RealWaste image dataset is intentionally not included in this repository.

## Run locally

Use Python 3.12 and create a virtual environment:

```bash
python -m venv .venv
```

Activate it, then install dependencies:

```bash
# Windows PowerShell
.venv\\Scripts\\Activate.ps1

# macOS/Linux
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Start the application from the repository root:

```bash
streamlit run app/app.py
```

## Deploy on Streamlit Community Cloud

1. Push this repository to a public GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub.
3. Create an app and select this repository and branch.
4. Set the main file path to `app/app.py`.
5. Select Python 3.12 if the platform asks for a Python version.
6. Deploy and wait for dependency installation and app startup.
7. Add the verified public app URL to the Live application section above.

The app runs on CPU and does not require access to the training dataset. The `models/best_model.pth` checkpoint must be present in the Git repository for the current configuration.

## Repository structure

```text
app/                 Streamlit application
configs/             Class mapping and model configuration
models/              Trained inference checkpoint
src/data/            Dataset and image transforms
src/inference/       Prediction pipeline
src/models/          CNN architecture
src/training/        Checkpoint utilities and training code
tests/               Automated tests
docs/                Project documentation
```

## Tests

```bash
pytest -q
```

## Dataset

The RealWaste image dataset is not distributed in this repository. See [`docs/DATASET_SETUP.md`](docs/DATASET_SETUP.md) for local training/evaluation dataset setup. The deployed inference app does not need the dataset.

## Limitations

- The classifier only predicts among the nine categories represented in its training data.
- A high softmax score does not prove that an image belongs to a supported category.
- Confidence/entropy thresholds are heuristics, not a validated out-of-distribution detector. The app displays the top candidate even when the configured heuristic is not passed, and warns users to interpret it cautiously.
- Mixed, blurry, low-light, or out-of-domain images may be misclassified.

## License

Add the appropriate license before public redistribution. Confirm the dataset and model redistribution terms before publishing derivative assets.
