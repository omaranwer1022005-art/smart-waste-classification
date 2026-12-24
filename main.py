import argparse
from src.inference.predictor import WastePredictor

def main():
    parser=argparse.ArgumentParser(description="Smart Waste Classification inference")
    parser.add_argument("image",help="Path to an image file")
    args=parser.parse_args()
    result=WastePredictor().predict(args.image)
    if result["accepted"]: print(f"Prediction: {result['label']}")
    else: print(result["message"])
    print(f"Candidate: {result['candidate']} | Confidence: {result['confidence']:.4f} | Entropy: {result['entropy']:.4f}")

if __name__ == "__main__": main()
