# Classificador de Cores (Roxo, Vinho, Azul Marinho, Cinza) — do zero com NumPy

Este pacote contém:
- **dataset/** com imagens 28x28 px de 4 classes: `roxo`, `vinho`, `azul_marinho`, `cinza` (splits `train/` e `test/`).
- **train_color_classifier.py** — Rede neural do zero (NumPy), treina e salva `model.npz` + `class_names.json`.
- **evaluate_color_classifier.py** — Carrega o modelo e classifica uma imagem PNG qualquer 28x28 (ou maior, será redimensionada pra 28x28).

## Requisitos
Python 3.9+ e:
```
pip install numpy pillow
```

## Como usar

1) (Opcional) Ver os dados:
```
tree dataset
```

2) Treinar o modelo:
```
python train_color_classifier.py --epochs 200 --lr 0.1 --batch_size 32 --data_root ./dataset --model_out model.npz
```
Durante o treino, são exibidas métricas de loss/accuracy. O modelo final vai para `model.npz` e as classes em `class_names.json`.

3) Avaliar em uma imagem:
```
python evaluate_color_classifier.py --model model.npz --image dataset/test/roxo/roxo_001.png
```

Se quiser testar com uma imagem nova, crie um PNG de qualquer tamanho com a cor dominante desejada e rode o comando acima. O script redimensiona para 28x28 automaticamente.

## Arquitetura da Rede
- Entrada: 28x28x3 (flatten → 2352)
- Oculta 1: 64 (ReLU)
- Oculta 2: 32 (ReLU)
- Saída: 4 (softmax)

Treinada com SGD em mini-batches, loss cross-entropy.

## Observações
- Não usa TensorFlow/PyTorch.
- Dataset tem variações leves (jitter) nas intensidades RGB para generalizar.
