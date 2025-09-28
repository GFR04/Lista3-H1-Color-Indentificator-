#!/usr/bin/env python3
# evaluate_color_classifier.py
# Uso:
#   python evaluate_color_classifier.py --model model.npz --image caminho_para_imagem.png

import os
import json
import argparse
import numpy as np
from PIL import Image

def load_image_as_vector(path):
    img = Image.open(path).convert("RGB").resize((28, 28))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = arr.reshape(-1)
    return arr

def softmax(logits):
    logits = logits - np.max(logits)
    exps = np.exp(logits)
    return exps / np.sum(exps)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="model.npz")
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--classes", type=str, default="class_names.json")
    args = parser.parse_args()

    # Carrega classes
    with open(args.classes, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    data = np.load(args.model)
    W1, b1 = data["W1"], data["b1"]
    W2, b2 = data["W2"], data["b2"]
    W3, b3 = data["W3"], data["b3"]

    x = load_image_as_vector(args.image)[None, :]  # (1, D)

    # Forward
    z1 = x @ W1 + b1
    a1 = np.maximum(0, z1)
    z2 = a1 @ W2 + b2
    a2 = np.maximum(0, z2)
    z3 = a2 @ W3 + b3
    probs = softmax(z3[0])

    pred_idx = int(np.argmax(probs))
    pred_name = class_names[pred_idx]
    print(f"Predição: {pred_name} (idx={pred_idx})")
    print("Probabilidades:")
    for i, p in enumerate(probs):
        print(f"  {class_names[i]}: {p:.4f}")

if __name__ == "__main__":
    main()
