### PYTORCH WORKFLOW
## EJEMPLO DE UN WORKFLOW DE PYTORCH END TO END
# Que es lo que se ve: 

diccionario = {1: "data (prepare and load)", 
               2: "build model",
               3: "fitting the modelo to data (training)",
               4: "making predictions and evaluating the model " ,
               5: "savind and loading the model",
               6: "putting it all togheter"
               }

print(diccionario)


import torch
from torch import nn
import numpy as np

import matplotlib.pyplot as plt

print(torch.__version__)

### 1. DATA (preparar y cargar)

# Data puede ser cualquier cosa en ml (hojas de excel, imagenes, videos, texto, audio, ADN, etc)
# ML tiene dos partes: pasar de data a numeros y hacer un modelo que aprenda patrones de esa data

# Para mostrar esto, creamos data "conocida" usando la funcion de regresion lineal
# Regresion lineal:  es un método estadístico que modela la 
# relación entre una variable dependiente (Y) 
# y una o más variables independientes (X) mediante una ecuación lineal
# Y_i = f(X_i, \beta) + e_i
#Usando una ecuacion de regresion lineal vamos a crear una linea directa con parametros "conocidos"

# Crear parametros "conocidos"

weight = 0.7 ## beta
bias = 0.3 ## e_i

## Crear DATA

start = 0
end = 1
step = 0.02

X = torch.arange(start, end, step).unsqueeze(dim=1) ## agrega una dim extra
y = weight * X + bias

print(X , y)
print(len(X), len(y))

### Dividir data en entrenamiento y test sets (UNO DE LOS CONCEPTOS MAS IMPORTANTES EN MACHINE LEARNING EN GENERAL)

## Crear un set de entrenamiento 80% y test 20% en nuestra data

train_split  = int(0.8 * len(X)) # un numero que representa el 80% del tamanio de X
print(train_split) ## el modelo se entrena en estos 40 numeros o samples, y los otros diez testea
X_train, y_train = X[: train_split] , y[:train_split] ## aca lo que estoy haciendo es todos los numeros hasta el train split que es el 80% de y e X
X_test, y_test = X[train_split:] , y[train_split:] ## ahora elijo los que estan despues del 80% 

print(len(X_train), len(X_test), len(y_train), len(y_test))


## Como podemos mejorar la visualizacion de data?

def plot_prediction(train_data= X_train, train_labels=y_train, test_data= X_test, test_labels=y_test, prediction=None):
    """
    Junta training data, test data y compara predicciones
    """
    plt.figure(figsize=(10, 7))

    #Mostrar training data en azul
    plt.scatter(train_data, train_labels , c="b", s= 4, label= "Training Data")
    #Mostrar test data en verde
    plt.scatter(test_data, test_labels , c="r", s= 4, label= "Test Data")

    if prediction is not None:
        plt.scatter(test_data, prediction, c="g", s=4, label="Predictions")

    # mostrar la leyenda
    plt.legend(prop={"size":14})
    #plt.show()




## 2. Contruir el Modelo

## un modelo de regresion lineal 
## crear una clase de regresion lineal

class LinearRegressionModelo(nn.Module):
## hereda de nn.Module, casi todo en Pytoch hereda de nn.Module = clase base para todas las redes neuronales 
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.rand(1, requires_grad=True, dtype= torch.float)) ## crea el atributo pesos, en el que accediendo a la 
        #clase padre, asigna del tipo Parameters, un tensor con numeros random entre 0 y 1, 
        # el requeries_grad= true indica que para ese tensor hay que calcular los gradiantes que no se que son
        self.bias = nn.Parameter(torch.rand(1, requires_grad=True, dtype=torch.float))

        ## Definimos un metodo Forward para definir la computacion o calculos en el modelo
    def forward(self, x: torch.Tensor) -> torch.Tensor: ## x es input data o training data 
        return self.weights * x + self.bias ## usando la formula de regresion lineal 

### forward es un metodo base que hereda de la clase nn.Module 

## Entonces que hace esta clase, empieza con numeros random, mira en el metodo a training data = x para representar mejor los numeros ideales 
# sirve para que mediante unos parametros random y un bias random, vaya al metodo forward, donde va a calcular mediante la funcion 
# de regresion lineal va a devolver un tensor por esos pesos y bias que le estamos dando, para intentar acercarce lo mas posible a 
# los parametros "conocidos" mediante dos algoritmos principales

#1. Gradient descent (requires_grad=true)
#2. Backpropagation 


### Pytorch Building Essentials

## torch.nn contiene todas las cosas para graficos computacionales (red neuronal)
## torch.nn.Parameter que parametros deberia intenrar y aprender, casi siempre es seteado por la clase padre
## torch.nn.Module es la clase basica para todas las nn, si la heredas deberias hacer un overwrite de forward()
## torch.optim donde todos los optimizadores viven, ayudan con los algoritmos
## def forward() Todos los nn.Modules clases necesitan que sobrescribas este metodo

### Ver que tiene adentro el modelo Pytorch
# para ver los parametros que tiene adentro
torch.manual_seed(42)

model_0 = LinearRegressionModelo()

## Mirar los parametros
print(LinearRegressionModelo.parameters(self=model_0))
print(list(model_0.parameters()))

## listar parametros nombrados

print(f'Parametros antes del modelo', model_0.state_dict())

## hay que entrenar el modelo hasta que se parezca lo maximo a 
print (weight, bias)


### Para hacer predicciones usamos torch.inferece_mode()
## para ver el poder de prediccion del modelo tenemos que saber como hace predicciones basandose en y_test  X_test
#  Cuando pasamos data por nuestro modelo va a correrlo por el metodo forward

## para hacer predicciones tiene que adivinar estos numeros
print(X_test, y_test)
with torch.inference_mode():
    y_preds = model_0(X_test)

print(y_preds)

plot_prediction(prediction=y_preds)

#plt.show()

plot_prediction()

### 3. Entrenar un modelo
## para poder moverlo de parametros desconocidos o random a que se acerquen mas a nuestros parametros conocidos, para una mejor representacion

### Una de las formas de medir cuanto mal lo hace en predicciones es usar una loss function, mientras mas bajo mejor
### Optimizer toma el loss del modelo y ajusta los parametros para mejorrar la loss function 

## Para Pytorch necesitamos
# A training loop
# A testing loop 

## Setup de una Loss Function

loss_fn = nn.L1Loss()

### Setup de Optimizer
### lr es igual a learning rate es un hiperparametro, es la cantidad de numeros que va a ajustar el optimizer  
optimizer = torch.optim.SGD(params=model_0.parameters(), lr=0.01)

### Construir un training y testing loop 
## Lo que se necesita para un training loop
# 0. Loop en la data que tenemos
# 1. Forward pass - data que pasa por el metodo/s forward o Forward propagation para hacer predicciones
# 2. Calcular el loss (comparar el foward pass predictions )
# 3. Optimizer zero grad
# 4. Loss backward - moverse atras en los calculos de la red neuronal, para calcular los gradiantes de cada paramtro con respecto a la loss
# backpropagation
# 5. Optimizer step - para ajustar los parametros y la loss (gradiant descent)

# Una epoca es un bucle por la data 
epochs = 100

#Trackear los diferentes valores
epoch_contador = []
loss_values = []
test_loss_values = []


# 0. loop en la data
for epoch in range (epochs):
    # Poner el modelo en training mode (default)
    model_0.train() ## train mode pone todos los parametros que tienen requiereGradient = true to require gradient
    
    #1. forward pass
    y_preds =  model_0(X_train) # a la funcion le paso con lo que quiero entrenar y me va a devolver sus predicciones

    #2. Calcular el loss
    loss = loss_fn(y_preds, y_train) # para calcular el loss le tengo que pasar las predicciones del modelo, y los resultados que se esperan para saber la diferencia
    print(f'Loss del modelo ', loss)
    # 3. Optimizer zero grad
    optimizer.zero_grad() ## pone el optimizer en zero para comenzar devuelta en cada loop

    # 4. Performar backprop en la loss con respecto a los paramtros del modelo
    loss.backward() ## 

    # 5. Gradient descent (optimizer)

    optimizer.step() # el optimizer step, lo que busca es bajar los parametros *(optimizandolos) para que esten en el punto mas bajo del loss
    #Testing
    model_0.eval() ## turns off distintos setting en el modelo que no son necesarios para testing/eval (dropout/batchnorm layers)
   
    with torch.inference_mode(): ## saca el gradient tracking y unas cosas mas que no son necesarias para testing
#1. se sigue haciendo el forward pass method 
        y_preds_new = model_0(X_test)

# calcular el loss del test pasandole las nuevas predicciones y los resultados que deberia obtener
        test_loss = loss_fn(y_preds_new, y_test)

    if epoch % 10 == 0: 
        epoch_contador.append(epoch)
        loss_values.append(loss)
        test_loss_values.append(test_loss)
        print(f'Metricas de la epoca', epoch, 'Parametros', model_0.state_dict(), 'Loss', loss, 'Test loss', test_loss)

print(f'Parametros despues del training loop', model_0.state_dict())

plot_prediction(prediction=y_preds_new)

plt.show()

plot_prediction()

## Plot de las loss curves

np.array(test_loss_values)
plt.plot(epoch_contador, np.array(torch.tensor(loss_values).cpu().numpy()), label = "Train loss") ## como los valores de los loss siguen en tensores, los tengo que pasar a un array de numpy en la cpu
plt.plot(epoch_contador, np.array(torch.tensor(test_loss_values).cpu().numpy()), label = "Test loss")
plt.title("Training y Test loss curvas")
plt.ylabel("Loss")
plt.xlabel("Epochs")
plt.legend()

plt.show()

plot_prediction()


### Guardar un modelo 

## Tres formas para guardar un modelo y cargarlo en pytorch

#1. torch.save() para guardar un objeto de python en pickle format
#2. torch.load() permite cargar un objeto cargado
#3. torch.nn.Module.load_state_dict() permite cargar un diccionario de un modelo para saber el estado de sus parametros


## para guardar un modelo con path

from pathlib import Path
MODEL_PATH = Path("models")
MODEL_PATH.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "modelo_01_pytorch_workflow.pt"

MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME

print(f"Guardando el modelo en ..", MODEL_SAVE_PATH)
torch.save(obj=model_0.state_dict(), f=MODEL_SAVE_PATH)


### Cargar un modelo de pytorch
## Guardamos solo el state_dict() del modelo en vez de todo el modelo, entonces creamos una nueva instancia y cargamos el guardado

loaded_model_0 = LinearRegressionModelo()

# Cargar el state_dict() va a cargar el modelo con los nuevo parametros

print(f"Antes de cargar el state_dict()", loaded_model_0.state_dict())

# Directamente puedo usar load state dict y ahi lo cargo con su path
loaded_model_0.load_state_dict(torch.load(f=MODEL_SAVE_PATH))

print(f"Antes de cargar el state_dict()",loaded_model_0.state_dict())


loaded_model_0.eval()
with torch.inference_mode():
    loaded_model_preds = loaded_model_0(X_test)

print(f"Predicciones", loaded_model_preds)
print(y_preds_new==loaded_model_preds)



## Tambien se puede hacer una clase de esta forma


class LinearRegressionModelV2(nn.Module):
    def __init__(self):
        super().__init__()
        ## Usar nn.Linear para crear los parametros del modelo, tambien llamado linear transform, probing layer, fully conected layer - todas implementan la formula de regresion lineal
        self.linear_layer = nn.Linear(in_features=1, out_features=1)

    def forward(self, x: torch.Tensor):
        return self.linear_layer(x)


torch.manual_seed(42)
model_1 = LinearRegressionModelV2()
print(model_1.state_dict())