### Pytorch computer vision 
#### 0. Librerias de cv 
### torchvision - libreria principal de pytorch
### torchvision.datasets -  tener datasets y data loading functions 
### torchvision.models - tener modelos de cv ya preentrenados
### torchvision.transforms - funciones para manipular la data (imagenes) para que sea util para un modelo de 
### ML 
### torch.utils.data.Dataset - para crear datasets con data 
### torch.utils.DataLoader - crea un iterable para cargar la data

import torch
from torch import nn 
import torchvision 
from torchvision import datasets, transforms, models
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
import numpy as np
import torchmetrics
from torchmetrics import Accuracy



### 1. Obtener un dataset
### El dataset que vamos a usar FashionMNIST (son imagenes de ropa en negro y blanco escritos a mano) 
### para descargar el dataset en la doc de pytorch hay muchos para descargar de torchvision.datasets

### 1.1 Preparar data para entrenar

train_data = datasets.FashionMNIST( root = "data", ### a donde descargar 
                                    train= True,## queremos training data o testing
                                    download = True,## queremos descargar
                                    transform= torchvision.transforms.ToTensor(), ## como queremos convertir la data 
                                    target_transform = None) ### como queremos convertir las labels o targets  

test_data = datasets.FashionMNIST(  root= "data", 
                                    train=False, 
                                    download=True, 
                                    transform = torchvision.transforms.ToTensor(),
                                    target_transform=None)

## Cuantas muestras 

print(f"Cantidad Muestras", len(train_data), len(test_data))


print (f"Como se ve la data", train_data[0])
print (f"Clases que tenemos en data", train_data.classes)
print (f"Clases que tenemos en data y en que label estan ", train_data.class_to_idx)
class_names = train_data.classes
imagen, label = train_data[0]
print (f"Shape de la imagen y label ", imagen.shape , label)
### Canal, alto y ancho
plt.imshow(imagen.squeeze(), cmap="gray")
plt.title(class_names[label])
plt.show()

torch.manual_seed(42)
fig = plt.figure(figsize=(9, 9))
rows, cols = 4, 4
for i in range(1, rows*cols+1):
    random_idx = torch.randint(0, len(train_data), size=[1]).item()
    img, label = train_data[random_idx]
    fig.add_subplot(rows, cols, i)
    plt.imshow(img.squeeze(), cmap="gray")
    plt.title(class_names[label])
    plt.axis(False)
plt.show()


### Estas imagenes necesitan layers non-linears o linear

### 2. Preparar el DataLoader
## El dataloader convierte la data en iterable por python, es decir queremos convertir la data en batches o mini batches
### porque? 
##1. porque es mas eficiente a nivel computacional, porque capaz que la GPU no puede mirar todas las imagenes de una
#entonces miramos a un batch size de 32, es decir 32 imagenes a la vez
##2. Da a la NN mas chances de actualizar los gradiantes o parametros cada epoca

### Setear el batch size

BATCH_SIZE = 32

## Poner el dataset en iterables

train_dataloader = DataLoader(dataset=train_data, batch_size=BATCH_SIZE, shuffle=True)
test_dataloader = DataLoader(dataset=test_data, batch_size=BATCH_SIZE, shuffle=False)

### Chequear que es lo que creamos 
print(F"DataLoaders: ", train_dataloader, test_dataloader)
print(F"Tamanio del train y test dataloader", len(train_dataloader), len(test_dataloader), "batch size de ", BATCH_SIZE )

### va a mirar batches de 1875 por vez y el ultimo batch va a tener un poco mas 
# Ver que hay adentro del train data loader

train_features_batch, train_labels_batch = next(iter(train_dataloader))
print(train_features_batch.shape, train_labels_batch.shape)
### mirar lo que hay dentro un batch random
torch.manual_seed(42)
random_idx = torch.randint(0, len(train_features_batch), size=[1]).item()
img, label= train_features_batch[random_idx], train_labels_batch[random_idx]
plt.imshow(img.squeeze(), cmap="gray")
plt.title(class_names[label])
plt.show()


### 3. Construir la base del modelo CV
## para construir varios modelo hay que construir un modelo base primero
## un modelo base es como una clase padre que tiene pocas y tus otros modelos la heredan


## crear una layer plana
flatten_model= nn.Flatten()
## obtener solo una muestra
x = train_features_batch[0]

### aplanar la muestra
output = flatten_model(x) ## hacer el forward pass en el modelo 

print(f'Shape del modelo antes de aplanar', x.shape)
print(f'Shape del modelo despues de aplanar', output.shape)

### para que sirve esto? 
# aplanar convierte [C, H, W] en un vector [C*H*W] para poder pasarlo a nn.Linear


class FashionMNISTModelV0(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.layer_stack = nn.Sequential(nn.Flatten(),
                                         nn.Linear(in_features=input_shape, out_features=hidden_units),
                                         nn.Linear(in_features=hidden_units, out_features=output_shape))

    def forward (self, x):
        return self.layer_stack(x)


torch.manual_seed(42)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
## poner el modelo con input parameters

model_0= FashionMNISTModelV0(input_shape=784, #28*28
                             hidden_units=10, 
                             output_shape=len(class_names)).to(device)
    
dummy_x = torch.rand(1, 1, 28, 28).to(device)
model_0(dummy_x)
## muestra los logits pasando por el modelo forward pass 

### 3.1 Crear loss fn, optimizer y metricas de evaluacion
## loss fn tienen que ser nn.CrossEntropyLoss porque es multiclass classification
## el optimizer va a hacer SGD como siempre
## para las metricas torchmetrics.accuracy
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model_0.parameters(), lr=0.1)
def accuracy(y_true, y_pred):
    correct = torch.eq(y_true, y_pred).sum().item() ## que se hace en esta linea con torch.eq se cuantos valores 
    #de prediccion son iguales a los reales, los suma y item() devuelve el tensor convertido a numero
    acc = (correct / len(y_pred)) * 100
    return acc


### 3.2 Crear una funcion para timear nuestros experimentos
## ML es muy experimental por eso hay que trackear:
## 1. La performance (metricas)
## 2. Cuan rapido va 

from timeit import default_timer as timer 
def print_train_time(start: float, end:float, device):
    # printea la diferencia de tiempo end y start
    total_time = end - start
    print(f'Tiempo de entrenamiento en', device, total_time, 'seconds')
    return total_time

start_time = timer()
end_time = timer()
print(print_train_time(start=start_time, end=end_time, device=device))
## 3.3 Crear training y teting loop en batches de data
#1. Loopear por epocas 
#2. Loopear por batches, training steps, calcular el loss por BATCH
#3. Lo mismo para testing 
#4. Printear
#5. Medir la velocidad en la que va el modelo

## importar tqdm (barra de progreso en modelo)
import tqdm
from tqdm.auto import tqdm

# poner el manual seed y empezar el timer 
torch.manual_seed(42)
train_time_start_on_cpu = timer()

## Setear el numero de epocas (menos epocas para entrenar mas rapido)
epochs = 3

for epoch in tqdm(range(epochs)):
    print(f'Epoch', epoch, '\n----')
    ### Training
    train_loss = 0
    ## agregar un loop para loopear por los batches
    for batch, (X, y) in enumerate(train_dataloader):
        model_0.train()
        X, y = X.to(device), y.to(device)
        ## 1. forward pass
        y_preds = model_0(X)

        #2.  calcular el loss
        loss = loss_fn(y_preds, y)
        train_loss += loss ### acumular el loss por batch
        ## 3. optimizer zero grad
        optimizer.zero_grad()
        ##4. backprop
        loss.backward()
        ##5. optimizer step
        optimizer.step()

    ## Mostrar lo que esta pasando
        if batch % 400 ==0: 
            print(f'Mirando a',  (batch*len(X)) / (len(train_dataloader.dataset)), 'samples')
## Dividir todo el train loss por el length del train dataloader
    train_loss /= len(train_dataloader)

    ### Testing
    test_loss, test_acc = 0, 0
    model_0.eval()
    with torch.inference_mode():
        for X_test, y_test in test_dataloader:
            X_test, y_test = X_test.to(device), y_test.to(device)
            ## Forward pass
            test_pred = model_0(X_test)

            ## Calcular el loss acumulado
            test_loss += loss_fn(test_pred, y_test)

            ## Calcular el acc acumulado
            test_acc += accuracy(y_true=y_test, y_pred=test_pred.argmax(dim=1))

        ## Calcular el loss por batch
        test_loss /= len(test_dataloader)
        ## Calcular el test acc por batch
        test_acc /= len(test_dataloader)
    ## Printear
    print(f'\nTrainLoss: ', train_loss, test_loss, test_acc)

train_time_end_cpu = timer()
total_train_time_model0 = print_train_time(start=train_time_start_on_cpu, end=train_time_end_cpu, device=device)

### 4. Hacer predicciones y ver resultados 

torch.manual_seed(42)
def eval_model(model: torch.nn.Module, data_loader: torch.utils.data.DataLoader, loss_fn: torch.nn.Modeule, accuracy):
    ## Retornar un diccionario que contiene los resultados de las predicciones del modelo
    loss, acc = 0, 0 
    model.eval()
    with torch.inference_mode():
        for X, y in data_loader:
            ### poner data en en device GPU
            X, y = X.to(device), y.to(device)
            ## hacer predicciones 
            y_pred = model(X)
            ## acumular loss por batch
            loss += loss_fn(y_pred, y)
            acc += accuracy(y_true=y, y_pred= y_pred.argmax(dim=1))

        loss /= len(data_loader)
        acc /= len(data_loader)
    return {'model_name', model.__class__.__name__, "model loss", loss.item(), 'model acc', acc}


## Calcular los resultados del modelo

model_0_results = eval_model(model=model_0, data_loader=test_dataloader, loss_fn=loss_fn, accuracy=accuracy)

print(model_0_results)


### Crear un modelo con layers no lineales
## 6. Modelo 1: Construir un mejor modelo con non linearidad
### aprendimos del modelo de no linearidad en 02 multiclass 
class FashionMNISTModelV1(nn.Module):
    def __init__(self, input_shape:int, output_shape:int, hidden_units:int,):
        super().__init__()
        self.layer_stack = nn.Sequential( nn.Flatten(),
                                        nn.Linear(in_features=input_shape, out_features=hidden_units),
                                        nn.ReLU(),
                                        nn.Linear(in_features=hidden_units, out_features=output_shape),
                                        nn.ReLU())
    def forward(self, x: ToTensor):
        return self.layer_stack(x)

torch.manual_seed(42)
torch.cuda.manual_seed(42)

model_1 = FashionMNISTModelV1(input_shape=784, hidden_units=10, output_shape=len(class_names)).to(device)


loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model_1.parameters(), lr=0.1)

## Crear una funcion para training loop (train step) y testing (test step)
def train_step(model: torch.nn.Module, data_loader: torch.utils.data.dataloader, loss_fn: torch.nn.Module, optimizer : torch.optim.Optimizer, accuracy_fn, device):
    train_loss, train_acc = 0, 0
    model.train()

    for batch, (X, y) in enumerate(data_loader):
        ## poner data en el target device
        X, y = X.to(device), y.to(device)    
        ## 1. forward pass
        y_preds = model(X)

        #2.  calcular el loss
        loss = loss_fn(y_preds, y)
        train_loss += loss ### acumular el loss por batch
        train_acc += accuracy_fn(y_true=y, y_pred=y_preds.argmax(dim=1))
        ## 3. optimizer zero grad
        optimizer.zero_grad()
        ##4. backprop
        loss.backward()
        ##5. optimizer step
        optimizer.step()

    
## Dividir todo el train loss por el length del train dataloader
    train_loss /= len(data_loader)
    train_acc /= len(data_loader)
    ## Mostrar lo que esta pasando
    print(f'Train loss', train_loss, 'Train acc', train_acc)

    
def test_step(model: torch.nn.Module, data_loader: torch.utils.data.dataloader, loss_fn: torch.nn.Module, accuracy_fn, device):
    ### Testing
    test_loss, test_acc = 0, 0
    model.eval()
    with torch.inference_mode():
        for X_test, y_test in data_loader:
            X_test, y_test = X_test.to(device), y_test.to(device)
            ## Forward pass
            test_pred = model(X_test)

            ## Calcular el loss acumulado
            test_loss += loss_fn(test_pred, y_test)

            ## Calcular el acc acumulado
            test_acc += accuracy_fn(y_true=y_test, y_pred=test_pred.argmax(dim=1))

        ## Calcular el loss por batch
        test_loss /= len(data_loader)
        ## Calcular el test acc por batch
        test_acc /= len(data_loader)
    ## Printear
    print(f'\nTest loss',  test_loss, ' Test acc', test_acc)


torch.manual_seed(42)

## Medir el tiempo
from timeit import default_timer as timer
train_time_start_on_gpu = timer()

## Epocas 
epochs = 3
for epoch in tqdm(range(epochs)):
    print(f"Epoch", epoch, '\n-------')
    train_step(model=model_1, data_loader=train_dataloader, optimizer=optimizer, loss_fn=loss_fn, accuracy_fn=accuracy, device=device)
    test_step(model=model_1, data_loader=test_dataloader, loss_fn=loss_fn, accuracy_fn=accuracy, device=device)



train_time_end_gpu = timer()
total_train_time_model1 = print_train_time(start=train_time_start_on_gpu, end=train_time_end_gpu, device=device)

### Algunas veces dependiendo de la data, la CPU es mas rapida que la GPU en entrenamiento, esto es porque?
## 1. Hay que copiarla a la GPU, lo que hace que tarde mas tiempo 
## 2. El hardware que se usa por lo general tiene mas computo en CPU que GPU




### Evaluar el modelo con un diccionario 
model_1_RESULTS= eval_model(model=model_1, data_loader=test_dataloader, loss_fn=loss_fn, accuracy=accuracy)
print(model_1_RESULTS)




