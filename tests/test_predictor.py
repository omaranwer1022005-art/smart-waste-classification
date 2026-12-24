from PIL import Image

from src.inference.predictor import WastePredictor


def test_trained_checkpoint_cpu_inference():
    predictor = WastePredictor(device="cpu")
    image = Image.new("RGB", (256, 256), color=(90, 130, 70))
    result = predictor.predict(image)

    assert result["candidate"] in predictor.names
    assert len(result["probabilities"]) == 9
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-5
    assert 0.0 <= result["confidence"] <= 1.0
