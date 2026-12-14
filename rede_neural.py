from sklearn.neural_network import MLPClassifier
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

print("=== Carregando dados ===")
digits = load_digits()
X, y = digits.data, digits.target

print(f"Dados: {X.shape[0]} amostras, {X.shape[1]} features")
print(f"Classes: {len(np.unique(y))} dígitos (0-9)")

# Dividir em treino e teste (80% treino, 20% teste)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n=== Configurando Rede Neural ===")
# hidden_layer_sizes=(100, 50) = 2 camadas: 100 neurônios e 50 neurônios
modelo = MLPClassifier(
    hidden_layer_sizes=(100, 50),
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42,
    verbose=True
)

print("\n=== Treinando ===")
modelo.fit(X_train, y_train)

print("\n=== Avaliando ===")
acuracia_treino = modelo.score(X_train, y_train)
acuracia_teste = modelo.score(X_test, y_test)

print(f"Acurácia no Treino: {acuracia_treino:.2%}")
print(f"Acurácia no Teste: {acuracia_teste:.2%}")

print("\n=== Relatório de Classificação ===")
y_pred = modelo.predict(X_test)
print(classification_report(y_test, y_pred))