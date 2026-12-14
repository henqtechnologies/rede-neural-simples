import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import matplotlib.pyplot as plt
from time import time
from torchvision import datasets, transforms
from torch import nn, optim

# 1. Preparação dos Dados
transform = transforms.ToTensor() # definindo a conversão de imagem para tensor

trainset = datasets.MNIST('./MNIST_data/', download=True, train=True, transform=transform) # Carrega a parte de treino do dataset
trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True) # Cria um buffer para pegar os dados por partes

valset = datasets.MNIST('./MNIST_data/', download=True, train=False, transform=transform) # Carrega a parte de validação do dataset
valloader = torch.utils.data.DataLoader(valset, batch_size=64, shuffle=True) # Cria um buffer para pegar os dados por partes

# 2. Definição da Arquitetura da Rede Neural
class RedeNeuralMNIST(nn.Module):
    def __init__(self):
        super(RedeNeuralMNIST, self).__init__()
        self.linear1 = nn.Linear(28 * 28, 128) # Camada de entrada (784 -> 128)
        self.linear2 = nn.Linear(128, 64)       # Camada oculta (128 -> 64)
        self.linear3 = nn.Linear(64, 10)        # Camada de saída (64 -> 10 dígitos)

    def forward(self, x):
        x = x.view(x.shape[0], -1)             # Aflata a imagem de (batch, 1, 28, 28) para (batch, 784)
        x = F.relu(self.linear1(x))             # Ativação ReLU na camada 1
        x = F.relu(self.linear2(x))             # Ativação ReLU na camada 2
        x = self.linear3(x)                     # Camada de saída (logits)
        return x

modelo = RedeNeuralMNIST()
print("=== Estrutura da Rede Neural ===")
print(modelo)

# 3. Definição da Função de Perda e Otimizador
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(modelo.parameters(), lr=0.003)

# 4. Loop de Treinamento
epochs = 5
print("\n=== Iniciando o Treinamento ===")
tempo_inicio = time()

for epoch in range(epochs):
    perda_acumulada = 0.0
    for imagens, etiquetas in trainloader:
        optimizer.zero_grad()                   # Zera os gradientes do passo anterior
        saida = modelo(imagens)                 # Forward pass
        perda = criterion(saida, etiquetas)     # Calcula o erro/perda
        perda.backward()                        # Backpropagation
        optimizer.step()                        # Atualiza os pesos da rede
        perda_acumulada += perda.item()

    perda_media = perda_acumulada / len(trainloader)
    print(f"Época {epoch + 1}/{epochs} - Perda Média (Loss): {perda_media:.4f}")

tempo_total = time() - tempo_inicio
print(f"\nTreinamento concluído em {tempo_total:.2f} segundos!")

# 5. Avaliação de Acurácia no Conjunto de Validação
print("\n=== Avaliando no Conjunto de Validação ===")
modelo.eval()
acertos = 0
total = 0

with torch.no_grad():
    for imagens, etiquetas in valloader:
        saidas = modelo(imagens)
        _, predicoes = torch.max(saidas, 1)
        total += etiquetas.size(0)
        acertos += (predicoes == etiquetas).sum().item()

acuracia = (acertos / total) * 100
print(f"Acurácia no conjunto de teste/validação: {acuracia:.2f}% ({acertos}/{total} acertos)")