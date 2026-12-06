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

epochs = 10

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

#import requests from pathlib

### Descargar helper functions  
# vamos a usar requests para descargar el archivo y pathlib para guardar el archivo en el disco
import requests
from pathlib import Path

# 1. Descargar el archivo
if Path("helper_functions.py").is_file():
    print("helper_functions.py ya existe")
else:
    response = requests.get("https://raw.githubusercontent.com/mrdbourke/pytorch-deep-learning/main/helper_functions.py")
    with open("helper_functions.py", "wb") as f:
        f.write(response.content)

from helper_functions import plot_predictions, plot_decision_boundary

### Plot decision boundry del modelo 

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.title("Train")

plot_decision_boundary(model_0_seq, X_train, y_train)



plt.subplot(1, 2, 2)
plt.title("Test")
plot_decision_boundary(model_0_seq, X_test, y_test)


#plt.show()


### Se divide en dos lineas azul y roja que son las predicciones, pero 
## nosotros necesitamos que sea circular como la data, eso es porque usamos 
## linear layers 

## Como mejoramos las predicciones del modelo 
## añadimos mas layers para que tenga mas data
## añadimos mas hidden units - de 5 a 10
## Añadir mas epocas 
## Cambiar la funcion de activacion 
## cambiar el lr 
## Cambiar la loss function 

### Estas opciones tienen que ver con la perspectiva del modelo porque 
### lo afectan directamente, mas que data
## Y poruqe se pueden cambiar los hiperparametros

## Primero vamos a intentar agregarle mas 
## hidden units 5 -> 10
## subir la cantidad de layers que contienen esas hidden units 2 -> 3
## subir la cantidad de epocas 100 -> 1000 


### Esto puede ser algo malo pero bueno, porque en realidad no sabes que de esta
# tres cosas puede ser la buena que mejora el modelo, se recomienda cambiar 
# una a la vez

class CircleModelV1(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_1 = nn.Linear(in_features=2, out_features=10)
        self.layer_2 = nn.Linear(in_features=10, out_features=10)
        self.layer_3 = nn.Linear(in_features=10, out_features=1)


    def forward(self, x):
        #z = self.layer_1(x) ## z es el acronimo para logits
        #z = self.layer_2(z)
        #z = self.layer_3(z)
        return self.layer_3(self.layer_2(self.layer_1(x))) ### esta forma de escribir la operacion aprovecha 
    #el aumento de la velocidad donde es posible detras de escenas 


model_1 = CircleModelV1().to(device)
print(model_1.state_dict())

# Crear una loss function y optimizer 
loss_fn = nn.BCEWithLogitsLoss()

optimizer = torch.optim.SGD(params= model_1.parameters(), lr= 0.1)


# escribir un training y testing loop

torch.manual_seed(42)
torch.cuda.manual_seed(42)

epochs = 1000

X_train, y_train = X_train.to(device), y_train.to(device)
X_test, y_test = X_test.to(device), y_test.to(device)

for epoch in range(epochs):
    model_1.train()

    y_logits = model_1(X_train).squeeze()
    y_pred = torch.round(torch.sigmoid(y_logits))

    loss = loss_fn(y_logits, y_train)
    acc = accuracy(y_true=y_train, y_pred = y_pred)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    model_1.eval()
    with torch.inference_mode():
        test_logits = model_1(X_test).squeeze()
        test_pred = torch.round(torch.sigmoid(test_logits))
        acc = accuracy(y_true=y_test, y_pred = test_pred)


    if epoch % 100 == 0: 
        print(f"Epoca {epoch}, Loss {loss}, Acc {acc}, Test Loss {test_loss}, Test acc{test_acc}  ")


plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.title("Train 2")

plot_decision_boundary(model_1, X_train, y_train)



plt.subplot(1, 2, 2)
plt.title("Test 2")
plot_decision_boundary(model_1, X_test, y_test)


plt.show()


## Bueno tampoco sirvio para nada, como vemos que es lo que esta mal, capaz la data lineal

### 5.1 Preparar data para saber si el modelo puede tener data lineal
## una forma de comprobar un problema grande es con uno chico y agregarle complejidad 
## para ver de que es lo que puede aprender el modelo 


weight = 0.7 ## beta
bias = 0.3 ## e_i

## Crear DATA

start = 0
end = 1
step = 0.02


X_regression = torch.arange(start, end, step).unsqueeze(dim=1)
y_regression = weight * X_regression + bias

## Crear train y test splits 
train_split  = int(0.8 * len(X_regression))
X_train_reg, y_train_reg = X_regression[: train_split] , y_regression[:train_split] ## aca lo que estoy haciendo es todos los numeros hasta el train split que es el 80% de y e X
X_test_reg, y_test_reg = X_regression[train_split:] , y_regression[train_split:]

plot_predictions(train_data=X_train_reg,
                train_labels= y_train_reg,
                test_data=X_test_reg,
                test_labels=y_test_reg)

### 5.2 Ajustar el modelo 1 (clasificacion binaria)para tener una linea recta 
### para modelos lineales tenemos un una feature para una label, para clasificacion dos para una

model_2 = nn.Sequential(nn.Linear(in_features=1, out_features=10), nn.Linear(in_features=10, out_features=10), nn.Linear(in_features=10, out_features=1)).to(device)

## loss y optimizer 

loss_fn= nn.L1Loss() ## regresion 
optimizer = torch.optim.SGD(model_2.parameters(), lr=0.1)
## Entrenar el modelo

torch.manual_seed(42)
torch.cuda.manual_seed(42)

epochs= 1000 

X_train_reg, y_train_reg = X_train_reg.to(device), y_train_reg.to(device)
X_test_reg, y_test_reg = X_test_reg.to(device), y_test_reg.to(device)


for epoch in range(epochs):

    y_pred = model_2(X_train_reg)
    loss = loss_fn(y_pred, y_train_reg)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    model_2.eval()

    with torch.inference_mode():
        test_pred = model_2(X_test_reg)
        test_loss = loss_fn(test_pred, y_test_reg)

    if epoch % 100 == 0:
        print(f"Epoca {epoch}, Loss {loss},  Test Loss {test_loss} ")


## mostrar la data en grafico 

#plot_predictions(train_data=X_train_reg.cpu(),
#                train_labels= y_train_reg.cpu(),
#                test_data=X_test_reg.cpu(),
#                test_labels=y_test_reg.cpu(),
#                predictions=y_preds.cpu())

plt.show()


### Para que nuestro modelo pueda aprender de los patrones tenemos que combinar lineal layers y non lineal layers
## Lo que faltaba era la non-linearity
## El modelo podria aprender patrones de una gran cantidad dada de lineas rectas y no lineas rectas


### 6.1 Recrear la non-linear data (circulos rojos y azules)

n_samples = 1000
X, y = make_circles(n_samples, noise=0.03, random_state=42)

plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.RdYlBu)
plt.show()

## poner la data en tensores

X= torch.from_numpy(X).type(torch.float)
y = torch.from_numpy(y).type(torch.float)


## Split into train y test sets

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(X_train[:5], y_train[:5])

### 6.2 Construir un modelo con non-linearity 

## Linear = linea recta 
## non-linear = una linea que no es recta, curva 
## Redes neonales artificiales son una combinacion de de linear y non-linear functions 

## Contstuir el modelo con non-linear activations
class CircleModelV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_1 = nn.Linear(in_features=2, out_features=10)
        self.layer_2 = nn.Linear(in_features=10, out_features=10)
        self.layer_3 = nn.Linear(in_features=10, out_features=1)

        self.relu = nn.ReLU()

    def forward(self, x):
        ## Donde se deberian poner las non-linear activation functions
        ## En el medio
        return self.layer_3(self.relu(self.layer_2(self.relu(self.layer_1(x)))))


model_3 = CircleModelV2().to(device)
print(model_3)

        
## Optimizer y loss function 

loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model_3.parameters(), lr=0.1)

### 6.4 Entrenar un modelo con non-linearity 


torch.manual_seed(42)
torch.cuda.manual_seed(42)

X_train, y_train = X_train.to(device), y_train.to(device)
X_test, y_test = X_test.to(device), y_test.to(device)

epochs = 1000

for epoch in range(epochs):
    model_3.train()
    y_logits = model_3(X_train).squeeze()
    y_pred = torch.round(torch.sigmoid(y_logits))

    loss = loss_fn(y_logits, y_train)
    acc = accuracy(y_true=y_train, y_pred=y_pred )

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()


    model_3.eval()

    with torch.inference_mode():
        test_logits = model_3(X_test).squeeze()
        test_pred = torch.round(torch.sigmoid(test_logits))
        test_loss = loss_fn(test_logits, y_test)

        test_acc = accuracy(y_true=y_test, y_pred=test_pred)

        if epoch % 100 == 0: 
                print(f"Epoca {epoch}, Loss {loss}, Acc {acc}, Test Loss {test_loss}, Test acc{test_acc}  ")


### 6.4 Evaluar el modelo 
## hacer predicciones

model_3.eval()
with torch.inference_mode():
    y_preds = torch.round(torch.sigmoid(model_3(X_test))).squeeze()
print(y_preds[:5], y_test[:5])

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.title("Train Modelo 3")

plot_decision_boundary(model_3, X_train, y_train)



plt.subplot(1, 2, 2)
plt.title("Test modelo 3")
plot_decision_boundary(model_3, X_test, y_test)

plt.subplot(2, 2, 2)
plt.title("Test modelo 2")
plot_decision_boundary(model_1, X_test, y_test)
plt.show()

### Replicar Non-liear y linear functions 

A= torch.arange(-10, 10, 1, dtype=float)
### Es una linea recta 
## pero como la convertimos en una curva o en una non-linear
## usando la formula que usa relu que es sacando el maximo de los negativos convirtiendolos a 0 y los numeros normales lo que hace __/ 

## tambien usando sigmoid que hace con un exponencial se haga una curva 

### 8. Poniendo todo de vuelta en un modelo clasificacion multiclase
### Clasificacion binaria - spam o no spam / fraude o no frade
### Claseificacion Mulitclase - gato o perro o gallina

## ver archivo 02_NN_Multiclass