import torch 
from torch import nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from helper_functions import plot_predictions, plot_decision_boundary
### Hyperparametros
NUM_CLASSES = 4 ## la cantidad de clases perro, gato, gallina y rata
NUM_FEATURES = 2 ## cantidad 
RANDOM_SEED = 42
n_samples = 1000 

## Crear data multiclass
X_blob, y_blob = make_blobs(n_samples, n_features=NUM_FEATURES, centers=NUM_CLASSES, cluster_std=1.2, random_state=RANDOM_SEED)


## Poner data en tensores

X_blob = torch.from_numpy(X_blob).type(torch.float)
y_blob = torch.from_numpy(y_blob).type(torch.long) ### este tensor tiene que estar en long porque CrossEntropyLoss solo admite numeros enteros como etiquetas


### Dividir la data en test y train sets

X_blob_train,X_blob_test, y_blob_train, y_blob_test = train_test_split(X_blob, y_blob, test_size=0.2, random_state=RANDOM_SEED)

### Mostrar la data 
plt.figure(figsize=(10, 7))
plt.scatter(X_blob[:, 0 ], X_blob[:, 1], c=y_blob, cmap=plt.cm.RdYlBu)

plt.show()

### 1. Construir el modelo


### Crear codigo agnostico par ael dispositivo 

device = "cuda" if torch.cuda.is_available() else "cpu"
print(device)


class BlobModel(nn.Module):
    def __init__(self, input_features, output_features, hidden_units=8):
        super().__init__()
        self.linear_layer_stack = nn.Sequential(
            nn.Linear(in_features=input_features, out_features=hidden_units),
            nn.ReLU(), ### Se pueden sacar poque la data puede separarse en lineas lineales
            nn.Linear(in_features=hidden_units, out_features=hidden_units),
            nn.ReLU(),### Se pueden sacar poque la data puede separarse en lineas lineales
            nn.Linear(in_features=hidden_units, out_features=output_features)
        )
    def forward(self, x):
        return self.linear_layer_stack(x)

#print(X_blob_train.shape, y_blob_train )
### Crear una instancia
modelo_multiclass = BlobModel(input_features=2, output_features=4).to(device)

### Crear una loss function y optimizer

loss_fn = nn.CrossEntropyLoss() ## para multiclass classification

optimizer = torch.optim.SGD(params=modelo_multiclass.parameters(), lr=0.1)

def accuracy(y_true, y_pred):
    correct = torch.eq(y_true, y_pred).sum().item() ## que se hace en esta linea con torch.eq se cuantos valores 
    #de prediccion son iguales a los reales, los suma y item() devuelve el tensor convertido a numero
    acc = (correct / len(y_pred)) * 100
    return acc

### Obtener predicciones de probabilidad para un modelo multiclase
### obtener los datos crudos del modelo

### En orden para evaluar y entrenar el modelo, tenemos que convertir las predicciones crudas -> predicciones de probabilidad -> respuestas de probabilidad
### Lo hacemos con una activacion function (softmax)
modelo_multiclass.eval()
with torch.inference_mode():
    y_logits = modelo_multiclass(X_blob_test.to(device))

## convertir datos crudos en predicciones de probabilidad
y_pred_probs = torch.softmax(y_logits, dim=1)

print(y_pred_probs[:5], y_blob_test[:5])


### Convertir las predicciones de probabilidad a respuestas o resultados

y_preds = torch.argmax(y_pred_probs, dim=1)
print(y_preds) ## Estas son las respuestas al examen, pero sin entrenar o estudiar


### Crear un training loop o testing loop para acertar las respuestas

torch.manual_seed(42)
torch.cuda.manual_seed(42)

### Poner la data en device 

X_blob_train, y_blob_train = X_blob_train.to(device), y_blob_train.to(device)
X_blob_test, y_blob_test = X_blob_test.to(device), y_blob_test.to(device)

epochs = 100

for epoch in range(epochs):
    modelo_multiclass.train()

    y_logits = modelo_multiclass(X_blob_train)
    ### Hago los dos pasos juntos
    y_preds = torch.softmax(y_logits, dim=1).argmax(dim=1)

    loss = loss_fn(y_logits, y_blob_train)
    acc = accuracy(y_true=y_blob_train, y_pred=y_preds)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    ### Testing 
    modelo_multiclass.eval()
    with torch.inference_mode():
        test_logits = modelo_multiclass(X_blob_test)
        test_preds = torch.softmax(test_logits, dim=1).argmax(dim=1)

        test_loss = loss_fn(test_logits, y_blob_test)
        test_acc = accuracy(y_true=y_blob_test, y_pred=test_preds)

    if epoch % 10 == 0:
            print(f'Metricas de la epoca', epoch,  'Accuraccy', acc, 'Loss', loss, 'Test loss', test_loss, 'Test acc', test_acc)

### Muy bieeeeen 100% acurracy 0.0172 de loss 

## Hacer grafg

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.title("Train")

plot_decision_boundary(modelo_multiclass, X_blob_train, y_blob_train)



plt.subplot(1, 2, 2)
plt.title("Test")
plot_decision_boundary(modelo_multiclass, X_blob_test, y_blob_test)


plt.show()

### 9. Metricas de classificacion (evaluar es lo mismo que entrenar)

### accuracy -  de 100 pruebas cuantas acerto?
# Precision
# Recall
# F1-Score
# Matriz de confusion
# Classification Report

from torchmetrics import Accuracy

torchmetric_accuracy = Accuracy().to(device)## estan en cpu primero hay que pasar a gpu
print(torchmetric_accuracy)



