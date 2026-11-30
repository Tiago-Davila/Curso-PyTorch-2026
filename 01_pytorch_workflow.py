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
        plt.scatter(test_data, test_labels, c="g", s=4, label="Predictions")

    # mostrar la leyenda
    plt.legend(prop={"size":14})
    plt.show()

plot_prediction()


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



## Entonces que hace esta clase, empieza con numeros random, mira en el metodo a training data = x para representar mejor los numeros ideales 
# sirve para que mediante unos parametros random y un bias random, vaya al metodo forward, donde va a calcular mediante la funcion 
# de regresion lineal va a devolver un tensor por esos pesos y bias que le estamos dando, para intentar acercarce lo mas posible a 
# los parametros "conocidos" mediante dos algoritmos principales

#1. Gradient descent (requires_grad=true)
#2. Backpropagation