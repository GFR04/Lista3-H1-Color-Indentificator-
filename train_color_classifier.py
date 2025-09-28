#!/usr/bin/env python3
# train_color_classifier.py
# Treino de uma rede neural do zero (NumPy), para classificar cores:
# Classes: roxo, vinho, azul_marinho, cinza
# Dataset esperado em ./dataset/train e ./dataset/test (gerado pelo pacote)

import os
import json
import argparse
import numpy as np
from PIL import Image

# --- Utils de dados ---
def load_dataset(split_dir, class_names):
    X = []
    y = []
    for idx, cname in enumerate(class_names):
        cdir = os.path.join(split_dir, cname)
        if not os.path.isdir(cdir):
            raise FileNotFoundError(f"Pasta não encontrada: {cdir}")
        for fname in os.listdir(cdir):
            if fname.lower().endswith(".png"):
                path = os.path.join(cdir, fname)
                img = Image.open(path).convert("RGB").resize((28, 28))
                arr = np.asarray(img, dtype=np.float32) / 255.0  # normalização 0-1
                # Converter para tons de cinza? Não: mantemos RGB e achatamos 28x28x3
                arr = arr.reshape(-1)  # vetor de 28*28*3 = 2352
                X.append(arr)
                y.append(idx)
    X = np.stack(X, axis=0)
    y = np.array(y, dtype=np.int64)
    return X, y

def one_hot(y, num_classes):
    oh = np.zeros((y.shape[0], num_classes), dtype=np.float32)
    oh[np.arange(y.shape[0]), y] = 1.0
    return oh

# --- Inicialização ---
def glorot_init(fan_in, fan_out, rng):
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_in, fan_out)).astype(np.float32)

# --- Ativações ---
def relu(x):
    return np.maximum(0.0, x)

def relu_grad(x):
    return (x > 0).astype(np.float32)

def softmax(logits):
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(logits)
    return exps / np.sum(exps, axis=1, keepdims=True)

# --- Perda ---
def cross_entropy(probs, y_true_onehot):
    # evita log(0)
    eps = 1e-12
    probs = np.clip(probs, eps, 1 - eps)
    return -np.mean(np.sum(y_true_onehot * np.log(probs), axis=1))

# --- Acurácia ---
def accuracy(probs, y_true):
    pred = np.argmax(probs, axis=1)
    return np.mean(pred == y_true)

# --- Modelo MLP ---
class MLP:
    def __init__(self, input_dim, hidden1, hidden2, output_dim, seed=42):
        rng = np.random.default_rng(seed)
        self.W1 = glorot_init(input_dim, hidden1, rng)
        self.b1 = np.zeros((1, hidden1), dtype=np.float32)
        self.W2 = glorot_init(hidden1, hidden2, rng)
        self.b2 = np.zeros((1, hidden2), dtype=np.float32)
        self.W3 = glorot_init(hidden2, output_dim, rng)
        self.b3 = np.zeros((1, output_dim), dtype=np.float32)

    def forward(self, X):
        z1 = X @ self.W1 + self.b1
        a1 = relu(z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = relu(z2)
        z3 = a2 @ self.W3 + self.b3
        probs = softmax(z3)
        cache = (X, z1, a1, z2, a2, z3, probs)
        return probs, cache

    def backward(self, cache, y_onehot):
        X, z1, a1, z2, a2, z3, probs = cache
        m = X.shape[0]

        # dL/dz3
        dz3 = (probs - y_onehot) / m  # derivada do softmax+crossentropy
        dW3 = a2.T @ dz3
        db3 = np.sum(dz3, axis=0, keepdims=True)

        # backprop camada 2
        da2 = dz3 @ self.W3.T
        dz2 = da2 * relu_grad(z2)
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        # backprop camada 1
        da1 = dz2 @ self.W2.T
        dz1 = da1 * relu_grad(z1)
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        grads = (dW1, db1, dW2, db2, dW3, db3)
        return grads

    def sgd_step(self, grads, lr):
        dW1, db1, dW2, db2, dW3, db3 = grads
        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W3 -= lr * dW3
        self.b3 -= lr * db3

    def save(self, path):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2, W3=self.W3, b3=self.b3)

    @staticmethod
    def load(path):
        data = np.load(path)
        model = MLP(1,1,1,1)  # dummy; we will overwrite
        model.W1 = data["W1"]; model.b1 = data["b1"]
        model.W2 = data["W2"]; model.b2 = data["b2"]
        model.W3 = data["W3"]; model.b3 = data["b3"]
        return model

def iterate_minibatches(X, y, batch_size, shuffle=True, seed=42):
    rng = np.random.default_rng(seed)
    indices = np.arange(X.shape[0])
    if shuffle:
        rng.shuffle(indices)
    for start in range(0, X.shape[0], batch_size):
        end = start + batch_size
        batch_idx = indices[start:end]
        yield X[batch_idx], y[batch_idx]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="./dataset", help="Raiz do dataset (contendo train/ e test/)")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--model_out", type=str, default="model.npz")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # classes fixas do pacote
    class_names = ["roxo", "vinho", "azul_marinho", "cinza"]
    num_classes = len(class_names)

    # Carrega dados
    train_dir = os.path.join(args.data_root, "train")
    test_dir = os.path.join(args.data_root, "test")

    X_train, y_train = load_dataset(train_dir, class_names)
    X_test, y_test = load_dataset(test_dir, class_names)

    # Dimensão de entrada (28*28*3)
    input_dim = X_train.shape[1]
    hidden1 = 64
    hidden2 = 32
    output_dim = num_classes

    # One-hot
    y_train_oh = one_hot(y_train, num_classes)

    # Modelo
    np.random.seed(args.seed)
    model = MLP(input_dim, hidden1, hidden2, output_dim, seed=args.seed)

    # Treino
    for epoch in range(1, args.epochs + 1):
        # Mini-batch SGD
        for Xb, yb in iterate_minibatches(X_train, y_train, args.batch_size, shuffle=True, seed=epoch):
            yb_oh = one_hot(yb, num_classes)
            probs, cache = model.forward(Xb)
            grads = model.backward(cache, yb_oh)
            model.sgd_step(grads, args.lr)

        # Avaliação por época
        train_probs, _ = model.forward(X_train)
        test_probs, _ = model.forward(X_test)
        train_loss = cross_entropy(train_probs, one_hot(y_train, num_classes))
        test_loss = cross_entropy(test_probs, one_hot(y_test, num_classes))
        train_acc = accuracy(train_probs, y_train)
        test_acc = accuracy(test_probs, y_test)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Época {epoch:03d} | loss_tr={train_loss:.4f} acc_tr={train_acc:.3f} | loss_te={test_loss:.4f} acc_te={test_acc:.3f}")

    # Salva modelo
    model.save(args.model_out)
    print(f"Modelo salvo em: {args.model_out}")

    # Salva mapeamento de classes
    with open("class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)
    print("class_names.json salvo.")

if __name__ == "__main__":
    main()
