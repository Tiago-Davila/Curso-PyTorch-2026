import torch
import numpy as np 

## Ejercicio 2

tensor_random = torch.rand(7, 7)
print(f"Tensor A y su shape",tensor_random, tensor_random.shape)

## Ejercicio 3

tensor_randomB = torch.rand(1, 7)
print(f"Tensor B y su shape", tensor_randomB, tensor_randomB.shape)

print(f"Multiplicacion de tensores con tensor B, transposed", torch.matmul(tensor_random, tensor_randomB.T))

## Ejercicio 4

RANDOM_SEED = 0
torch.manual_seed(RANDOM_SEED)
tensor_randomx = torch.rand(7, 7)
torch.manual_seed(RANDOM_SEED)
tensor_randomz = torch.rand(1, 7)

print(tensor_randomz, tensor_randomx)
print(tensor_randomx==tensor_randomz)

print(f"Multiplicacion de tensores con tensor z, con seed", torch.matmul(tensor_randomx, tensor_randomz.T))

## Ejercicio 5
seed = 1234
torch.cuda.manual_seed(seed)

## Ejercicio 6
SEED_EJ6 = 1234
torch.manual_seed(RANDOM_SEED)
tensor_ej6A = torch.rand(2, 3)
torch.manual_seed(RANDOM_SEED)
tensor_ej6B = torch.rand(2, 3)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(torch.version.cuda)         # None significa que no tiene CUDA
print(torch.cuda.is_available())

tensorA_enGPU = tensor_ej6A.to(device)

tensorB_enGPU = tensor_ej6B.to(device)


## Ejercicio 8 y 9
print(tensor_ej6B.max())
print(tensor_ej6A.min())

print(tensor_ej6B.argmax())
print(tensor_ej6A.argmin())

## Ejercicio 10

SEED = 7
torch.manual_seed(SEED)
tensor_random10 = torch.rand(1, 1, 1, 10)
tensor_squeezed = tensor_random10.squeeze()

print(tensor_random10, tensor_random10.shape)
print(tensor_squeezed, tensor_squeezed.shape)
