## 00 Pytoch fundamentals

import torch
#2.15.0+cu132
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


print(torch.__version__)


##Introduccion de Tensores ##################################################################################################################################
### Crear tensores - Se crean utilizando torch.Tensor()
#scalar
scalar = torch.tensor(7)
scalar 

scalar.ndim


#Volver a tener un tensor como Int 
scalar.item()


print("scalar:", scalar)
print("dimensiones del scalar:", scalar.ndim)
print("valor del scalar:", scalar.item())


#Vector
vector = torch.tensor([7,7])
vector.ndim #devuelve la cantidad de corchetes cerrados


vector.shape# devuelve el size del vector

print("vector:", vector)
print("dimensiones del vector:", vector.ndim)
print("forma del vector:", vector.shape)



# MATRIX
MATRIX = torch.tensor([[7, 7], [7, 8]])


MATRIX.ndim # 2 
MATRIX[0] # [7, 7]
MATRIX.shape # ([2, 2])

print("MATRIX:", MATRIX)
print("dimensiones de MATRIX:", MATRIX.ndim)
print("primera fila:", MATRIX[0])
print("forma de MATRIX:", MATRIX.shape)



# TENSOR 
TENSOR = torch.tensor([[[1, 2, 45], [3, 5, 2], [2, 3, 5]]])

print("TENSOR:", TENSOR)
print("dimensiones de TENSOR:", TENSOR.ndim)
print("forma de TENSOR:", TENSOR.shape)
print(TENSOR[0])

### RANDOM TENSORS 
## Porque random tensors : Son importantes porque en la forma en la que NN aprenden es con random numbers, 
## y los ajustan para representar mejor la data 

#Crear un random tensor of size (3, 4)##################################################################################################################################

random_tensor = torch.rand(3, 4, 4)

print (random_tensor)
print(random_tensor.ndim, random_tensor.shape)


##ndim es el numero de dimensiones, es decir de corchetes que contienen otros corchetes, si tenemos dos conjuntos de corchetes = dim 2
## shape es para saber fila * columnas


### Crear un random tensor con un SHAPE similar a un tensor de una imagen ##################################################################################################################################
random_image_size_tensor = torch.rand(size= (224, 224, 3)) #altura, ancho y colores rojo, verde y azul


## Neural networks empiezan con numeros random -> miran la data -> los cambian -> vuelven a mirar -> y los actualizan otra vez

### Ceros y Unos ##################################################################################################################################

#Todo ceros
zero = torch.zeros(3, 4)
print(zero)

ones = torch.ones(3, 4)
print(ones)


##dytype - default data type torch.float - float32
print(ones.dtype)


### Crear un rango de tensores y tipos de tensores
##torch.range

print((torch.arange(0, 10)))


one_to_ten = torch.arange(start=1, end=  10000, step=55) 
print (one_to_ten)

## tensors like

ten_zeros = torch.zeros_like(input=one_to_ten)
print(ten_zeros)


### Tensor Datatypes ########################################################################################
# los datatypes son de los tres problemas con los que se encuentra normalmente en Pythorch y DL
# 1. El tensor no tiene el DATATYPE correcto
# 2. El tensor no tiene el SHAPE correcto - para la multiplicacion de tensores
# 3. El tensor no esta en el DEVICE correcto - default "cuda"
float_32_tensor = torch.tensor([3.0, 3.2, 56.4], dtype=None, ### tipo de tensor ej float32, 16
                                                device=None, ### Que tipo de dispositivo corre el tensor
                                                requires_grad=False ## Wheter or not to track gradients with this tensors operations
)



### que significa en la documentacion de pythorch, los datatypes ej, 32-bit-floating-point
## tienen que ver con la capacidad de computo, y tiene que ver con la cantidad de numeros que sirven para la precision y detalle con la que el 
## modelo puede predecir


float_16_tensor = float_32_tensor.type(torch.float16)
print (float_16_tensor)
print (float_32_tensor)
print (float_16_tensor * float_32_tensor)


int_32_tensor = torch.tensor([3, 5, 6], dtype=torch.int32)
print(int_32_tensor*float_32_tensor)



### Obtuvimos informacion de los Tensores
# los datatypes son de los tres problemas con los que se encuentra normalmente en Pythorch y DL
# 1. El tensor no tiene el DATATYPE correcto - SOLUCION: para saber el datatype usar tensor.dtype y cambiar con tensor.type
# 2. El tensor no tiene el SHAPE correcto - para la multiplicacion de tensores - SOLUCION: para saber tensor.shape
# 3. El tensor no esta en el DEVICE correcto - default "cuda" - SOLUCION: para saber tensor.device



algun_tensor = torch.rand(3, 4)
print(algun_tensor)
print(f"El tipo del tensor es: ", algun_tensor.dtype)
print(f"El Shape del tensor es: ", algun_tensor.shape)
print(f"El device del tensor es: ", algun_tensor.device)


### Modificar Tensores (Operaciones de tensores) como suma, resta, multiplicacion (por elementos), division, multiplicacion de matrices
# para saber patrones de modelos hay una combinacion de las operaciones


## Suma de tensores 

tensor_uno = torch.tensor([2, 2, 3])
print(tensor_uno + 10) 
#multiplicacion
print(tensor_uno * 10)
#Resta 
print(tensor_uno - 10) 

# O 

print(torch.mul(tensor_uno, 10))
print(torch.add(tensor_uno, 10))
print(torch.sub(tensor_uno, 10))
print(torch.div(tensor_uno, 10))


#Multiplicacion de matrices

#hay dos formas de hacer multiplicacion en neural networks y DL
# Por elemento multiplicar, multiplicar cada elemento de la matriz por un numero
# Multiplicacion de matrices, multiplicar una matriz por otra matriz (dot product) 

print(torch.matmul(tensor_uno, tensor_uno)) ## 2 . 2 + 2. 2 + 3. 3 = 17

## o 

value = 0

for i in range (len(tensor_uno)): 
    value += tensor_uno[i] * tensor_uno[i]
print(value)

## Recorrer con for loop tarda mas tiempo que usar directamente una funcion propia de Pytorch



### Uno de los errores mas comunes de DL es SHAPE 
## para que la operacion de multiplicacion de matrices 
# 1. Las  dimensiones de cada matriz interna deben ser iguales  ej torch.matmul(tensor.rand([2,3]) * tensor.rand([2,3])) da error 
# 2. La matriz resultante tiene la shape de las dimensiones de afuera de la matriz ej ej torch.matmul(tensor.rand([2,3]) * tensor.rand([3,2]))
# va a dar un tensor.shape = ([2, 2])

tensor_prueba1 = torch.rand([3, 3])
tensor_prueba2 = torch.rand([3, 24])

print(torch.matmul(tensor_prueba1, tensor_prueba2))


### Shapes para multiplicacion de matrices

tensor_A = torch.tensor([[1, 2], [3, 4], [5, 6]])
tensor_B = torch.tensor([[7, 8], [9, 10], [11, 12]])

#torch.mm(tensor_A, tensor_B) ## mm es matmul pero reducido

### da error porque es 3x2 x 3x2 da erroe 1
### se puede manipular el SHAPE de un tensor para que no de errro
## Un transpose cambia los ejes o dimensiones de un tensor
print(tensor_B.shape)
print(tensor_A.shape)
print(tensor_B.T.shape)
print(torch.mm(tensor_A, tensor_B.T)) ## ahora da bien

##Agregacion de Tensores (min, max, sum, etc)###########################################################

tensor_x = torch.arange(0, 100, 10)

print(tensor_x.min())
#tensor_x.mean()# da error por el datatype tiene que ser float u otro pero no Long
print(tensor_x.type(torch.float32).mean())
print(tensor_x.max())
print(tensor_x.sum())

### Encontrar la posicion de de cada agregacion

print(tensor_x.argmax())
print(tensor_x.argmax())

#### Reshaping, stacking, squeezing y unsqueezing tensors

## Reshaping - reshapes un tensor a una determinada shape
## View- devuelve una vista de un tensor de un shape pero en memoria sigue siendo el mismo tensor de antes
## Stacking - combinar multiples tensores uno arrriba del otro (vstack) o al costado (hstack)
## Squeeze - saca todas las "1" dimensiones de un tensor
## Unsqueeze - agrega un "1"  dimension a un tensor
## Permute  - devuelve una vista de un tensor pero con sus dimensiones cambiadas de un modo


x = torch.arange(1, 11)
print(x, x.shape)
#x_reshaped = x.reshape(1, 7)## da error porque no se puede por la cantidad de elementos
x_reshaped = x.reshape(1, 10) # esta bien
x_reshaped = x.reshape(5, 2) # esta bien
print(x_reshaped, x_reshaped.shape)

z = x.view(2, 5)
print(z, z.shape)

### cambiar z cambia x porque view cambuia la vista desde el espacio de memoria porque la comparten, entonces cuando se modifican se hacen los dos

# Stack tensores arriba de otro

X_stacked = torch.stack([x, x, x, x], dim = 1)
print(X_stacked)

## Squeeze and Unsqueeze 

y = torch.arange(11, 21)
print(y, y.shape)

y_squeezed = y.squeeze()
print(f"Y squezeed y shape", y_squeezed, y_squeezed.shape)

z_unsqueeze = y.unsqueeze(dim=1)
print(f"y unsqueeze",  z_unsqueeze)
print(f"y unsqueeze shape", z_unsqueeze.shape)


##PERMUTE 
# devuelve un view del tensor original pero permutada, permutada significa cambiar el orden de las dimensiones

x_original = torch.rand(size=(224, 224, 3)) #alto, ancho y colores

#para cambiar el eje o el orden de las dimensiones usamos torch.permute

x_permutada = x_original.permute(2, 0, 1) # para poner color-alto-ancho, ponemos el index 2 (color) primero  y despues el alto y el ancho index

print(f'El original alto-ancho-color', x_original.shape)
print(f'El permutado color-alto-ancho', x_permutada.shape)


## Indexing(seleccionar data de tensores)

## indexar con pytorch es parecido a NumPY

t = torch.arange(10, 100, 10).reshape(1, 3, 3)
print(t)
#Para indexar

print(t[0, 1, 2])

# Tambien se puede usar ":" para seleccionar todos los de un mismo elemento

print(t[ 0, 2, :])
print(t[ :, 1, 1])


## Pytorch tensores y Numpy

# Numpy es una libreria scientifica popular para calculos de computo
# y por esto pytorch tiene que interactuar con el
# ahi veces que para usar la libreria hay que pasar un tensor de torch -> numpy y de numpy -> torch, se hace con:
#numpy -> torch

#    tensor.from_numpy(ndarray)

#torch -> numpy

#     torch.Tensor.numpy()


import numpy as np

array = np.arange(1.0, 8.0)
tensorr = torch.from_numpy(array)
#cuando se convierte, el dytype default de numpy es float64, entonces el tensor de torch pasa a ser float64, es decir le cambia el dtype
print(f"numpy", array, "Torhc", tensorr)

array = array + 1
#si cambias el array no cambias el tensor, porque tiene un espacio diferente en memoria
print(f"numpy", array, "Torhc", tensorr)


# tensor -> numpy

tensor_ones = torch.ones(4)

numpy_tensor= tensor_ones.numpy()
print(f"numpy", numpy_tensor, "torch", tensor_ones)
print(f"numpy", numpy_tensor.dtype, "torch", tensor_ones.dtype)# torch tambien cambia el dtype del array de numpy


## Que pasa si se cambia el tensorm con el tensor de numpy
tensor_ones = tensor_ones + 1
print(numpy_tensor, tensor_ones)


## Reproducibility (intentar hacer random de randoms ?)
#sabemos que las redes neuronales tienen numeros como input, hacer operaciones con tensores, actualizan esos nunmeros para representar de una forma mejor la data
# y eso lo hacen en loop
#para reducir la randomnerizacion en nns existe el concepto de random seed
#lo que hace es agregar "sabor" a lo random

tensor_randomA = torch.rand(3, 4)
tensor_randomB = torch.rand(3, 4)
print(tensor_randomA,tensor_randomB)
print(tensor_randomA==tensor_randomB)

#Hacer un random pero reproducible tensor
RANDOM_SEED = 65
torch.manual_seed(RANDOM_SEED) ## solo sirve para la siguiente linea de codigo, por eso dos veces
random_tensorC = torch.rand(3, 4)
torch.manual_seed(RANDOM_SEED)
random_tensorD = torch.rand(3, 4)
print(random_tensorC, random_tensorD)
print(random_tensorC==random_tensorD)

#hace que salgan los mismos numeros, para reproducibilidad es lo que sirve 

#Correr tensores y objetos Pytorch en GPUs (y hacer computo mas rapido)

# con google colab - kaggle - u otros
# usar una propia requiere un setup mas complicado

# para saber si tenes cuda y acceso



device = "cuda" if torch.cuda.is_available() else "cpu"

print(device)

## para poner tensores en GPU porque la gpu es mucho mas rapida en calculos

# crear un tensor se hace por default en CPU

tenosr = torch.tensor([1, 2, 3])

print(tenosr, tenosr.device)

#Mover un tensor a GPU si es posible

tensor_en_gpu = tenosr.to(device)
print(tensor_en_gpu)

## Moverlos a CPU devuelta, porque en numpy solo se puede procesar con la CPU

tensor_en_cpu = tensor_en_gpu.cpu().numpy
print(tensor_en_cpu)