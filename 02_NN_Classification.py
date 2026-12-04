import torch 
from torch import nn
import numpy as np
import matplotlib.pyplot as plt

### 02. Neural Network clasiffication with pytorch 

## Clasificacion es un problema en donde se predice si algo es una cosa u otra cosa ej: este mail es SPAM o NO SPAM, una cosa o la otra

## 1. Hacer data clasificada para empezar 
import sklearn 
from sklearn.datasets import make_circles

# Hacer 1000 samples
n_samples = 1000
# Crear circulos
X, y = make_circles(n_samples, noise=0.03, random_state=42)

print(len(X), len(y))

print(f"Primeras muestras de X {X[:5]}")
print(f"Primeras muestras de y {y[:5]}")

## Hacer un DataFrame de data circular
import pandas as pd

circles = pd.DataFrame({"X1": X[ :, 0], 
                        "X2": X[:, 1], 
                        "label": y})

print(circles.head(10))

## Mostrar 

plt.scatter(x=X[: , 0], y=X[:, 1], c=y, cmap=plt.cm.RdYlBu)

#plt.show()


## La data con la que estamos trabajando se conoce como un toy dataset, ya que es muy suficientemente chico como para experimentar pero tiene un tamaño para practicar lo fundamental

### 1.1 Checkear inputs y output shapes

print(X.shape, y.shape)

X_sample = X[0]
y_sample = y[0]

print(X_sample, y_sample)
print(X_sample.shape, y_sample.shape)

### 1.2 Poner la data en tensores y crear splits de entrenamiento y testing
# Poner la data en tensores

X_TENSOR = torch.from_numpy(X).type(torch.float) ## para pasar a un tensor y ponerlo en float32
y_tensor = torch.from_numpy(y).type(torch.float)


print(type(X_TENSOR), X_TENSOR.dtype)


### Dividir la data en entrenamiento y testing sets

from sklearn.model_selection import train_test_split

X_train , X_test, y_train, y_test = train_test_split(X_TENSOR, y_tensor, test_size=0.2, random_state=42) ## test 20% va a ir a test 


print(len(X_train), len(X_test), len(y_train),len(y_test))

### .2 Construir el modelo

## Vamos a construir un modelo para clasificar los puntos rojos y azules
# Para eso necesitamos
# 1. Setup de codigo agnostico, para que corra en GPU
# 2. Construir el modelo, subclase de nn.Module 
# 3. Definir loss function y optimizer 
# 4. Crear un training y testing loop 

device = "cuda" if torch.cuda.is_available() else "cpu"

print(device)


## Creamos la clase que extienda de nn.Module

class CircleModelV0(nn.Module):
    def __init__(self):
        super().__init__()
        ##2. Crear dos nn.Linear layers que son capaces de manejar nuestra data
        self.layer_1 = nn.Linear(in_features=2, out_features=5)### toma dos parametros y devuelve hasta 5 parametros
        self.layer_2 = nn.Linear(in_features=5, out_features=1)### toma 5 parametros de la layer anterior y devuelve 1 parametro, es decir el mismo shape que y

    

    def forward(self, x):
        return self.layer_2(self.layer_1(x))

### Instanciar el modelo y mandarlo a GPU

model_0 = CircleModelV0().to(device)
print(model_0)
print(next(model_0.parameters()).device)


### Replicamos la clase de arriba usando nn.Sequential()
## Lo unico que cambia es el nombre y la forma en la que se construye, la idea de esta clase es decirle que va ir sequencial, 
## va a hacer el metodo forward primero por la layer 1 y despues por la layer 2
model_0_seq = nn.Sequential(nn.Linear(in_features=2, out_features=5), 
                            nn.Linear(in_features=5, out_features=1)).to(device)

print(model_0_seq.state_dict()) ### Primero da 10 numeros porque la primera layer toma 2 y devuelve 5 5x2 10 mas el bias que son 5  y 
#para la layer 2 son 5 numeros los que toma y solo uno el que devuelve (features) entonces 5 mas el bias 6 


### Hacer predicciones 
with torch.inference_mode():
    preds_untrained = model_0_seq(X_test.to(device))
print(f"Tamanio de las predicciones y shape",  len(preds_untrained), preds_untrained.shape)
print(f"Tamanio de las Test y shape",  len(X_test), X_test.shape)
print(f"primeras 10 predicciones", torch.round(preds_untrained[:10]) )
print(f"primeros 10 resultados",  y_test[:10])


### 2.1 Loss function y Optimizer
## para regresion usamos nn.L1Loss MAE, pero no funciona con modelos de clasificacion 
## para predecir un numero (regresion) MAE/MSE (mean absolute/squared error)
## para clasificacion Binary Cross Entropy o categorical cross entropy 
## Para optimizadores lo mas comunes son SDG o Adam como en regresion, pero hay mas 


### Para la loss function vamos a usar torch.nn.BCEWithlogitsLoss() y para Optimizadores torch.optim
## Que es un Logit? 


#loss_fn = nn.BCELoss() ## requiere que los inputs pasen por la activacion sigmoid
loss_fn = nn.BCEWithLogitsLoss() ## tiene el sigmoid activation function ya en la clase
## que es un Sigmod?

optimizer = torch.optim.SGD(params=model_0_seq.parameters(), lr=0.1)


## Calcular accuracy del modelo, que tan acertado es de los 100 ejemplos que porcentaje acierta en cada epoca

def accuracy(y_true, y_pred):
    correct = torch.eq(y_true, y_pred).sum().item() ## que se hace en esta linea con torch.eq se cuantos valores 
    #de prediccion son iguales a los reales, los suma y item() devuelve el tensor convertido a numero
    acc = (correct / len(y_pred)) * 100
    return acc

### 3. Entrenar el modelo 
# Primero creamos el training loop

## 1. Foward pass
## 2. Calcular el loss
## 3. Optimizar zero grad
## 4. Loss backward (backprop)
## 5. Optimizer step (gradient descent)


## 3.1 Yendo de Logits crudos > predicciones de probabilidad > resultados
## los output de nuestro modelo van a hacer logits crudos
## podemos convertirlos en prediccion de probabiliad pasandolos por alguna funcion de de activacion (sigmoid (binary), softmax(multiclass))
## despues los podemos convertir a predicciones de los resultados, redondeandolos o haciendo torch.argmax()

## Para ver los primeros 5 outputs del forward pass en la data test
model_0_seq.eval()
with torch.inference_mode():
    y_logits = model_0_seq(X_test.to(device))[:5]
print(y_logits) ## tenemos que pasarlo a predicciones de probabilidad con sigmoid en este caso
## esto quiere decir que hay que pasarlo a un numero entre uno y cero para despues redondearlo, si es mayor a 0.5 =1 y es menor = 0
y_pred_probs = torch.sigmoid(y_logits)
print(y_pred_probs) ## ahora podemos pasarlo a numeros redondos

y_preds = torch.round(y_pred_probs)

# esto es lo mismo pero en una linea logits > prediction probs > pred labels
y_pred_labels = torch.round(torch.sigmoid(model_0_seq(X_test.to(device))))

# Fijarse si esta bien 
#print(torch.eq(y_preds.squeeze(), y_pred_labels.squeeze()))


### 3.2 Hacer training loop y testing loop

X_train, y_train = X_train.to(device), y_train.to(device) 
X_test, y_test = X_test.to(device), y_test.to(device) 

epochs = 100 

for epoch in range(epochs):
    model_0_seq.train()

    # 1. forward pass para calcular los logits del modelo 
    y_logits = model_0_seq(X_train).squeeze()
    y_preds = torch.round(torch.sigmoid(y_logits)) ## en una misma linea los redondeo y los hago probabilidad

    # 2. Calcular loss y acc
    loss = loss_fn(y_logits, y_train )# tengo que pasarle logits porque es BCEWithLogitsLoss 
    acc = accuracy(y_true=y_train, y_pred=y_preds) 

    # 3. Optimizer zero grad
    optimizer.zero_grad()

    #4. Backprop

    loss.backward()

    #5 Optimizer step 
    optimizer.step()

    #Testing 
    model_0_seq.eval()


    with torch.inference_mode():
        test_logits = model_0_seq(X_test).squeeze()
        test_pred = torch.round(torch.sigmoid(test_logits))


        #2. calcular test loss y acc 

        test_loss = loss_fn(test_logits, test_pred)
        test_acc = accuracy(y_true=y_test, y_pred=test_pred)

    if epoch % 10 == 0:
        print(f'Metricas de la epoca', epoch,  'Accuraccy', acc, 'Loss', loss, 'Test loss', test_loss, 'Test acc', test_acc)


### 4. Hacer predicciones y evaluarlos 
## de las metricas parece que el modelo no aprendio nada, para inspeccionarlo hacemos predicciones y las visualizamos
# para hacerlo vamos a importar una funcion llamada plot_decision_boundary()

import requests from pathlib

### Descargar helper functions