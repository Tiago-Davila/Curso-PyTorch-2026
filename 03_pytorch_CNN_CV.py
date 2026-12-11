### Construir un CNN o tambien llamadas ConvNets
## Son conocidas por hallar patrones de forma facil en imagenes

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
import tqdm 
from tqdm.auto import tqdm
train_data = datasets.FashionMNIST( root = "data", ### a donde descargar 
                                    train= True,## queremos training data o testing
                                    download = False,## queremos descargar
                                    transform= torchvision.transforms.ToTensor(), ## como queremos convertir la data 
                                    target_transform = None) ### como queremos convertir las labels o targets  

test_data = datasets.FashionMNIST(  root= "data", 
                                    train=False, 
                                    download=False, 
                                    transform = torchvision.transforms.ToTensor(),
                                    target_transform=None)
### Setear el batch size

BATCH_SIZE = 32
class_names = train_data.classes

## Poner el dataset en iterables

train_dataloader = DataLoader(dataset=train_data, batch_size=BATCH_SIZE, shuffle=True)
test_dataloader = DataLoader(dataset=test_data, batch_size=BATCH_SIZE, shuffle=False)


class FashionMNISTModelCNN(nn.Module):
    def __init__(self, input_shape:int, hidden_units:int, output_shape:int):
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(in_channels= input_shape, out_channels=hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels= hidden_units, out_channels=hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(in_channels= hidden_units, out_channels=hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels= hidden_units, out_channels=hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(nn.Flatten(),
                                        nn.Linear(in_features=hidden_units*7*7, out_features=output_shape))


    def forward(self, x):
        x = self.conv_block_1(x)
        #print('Shape de la conv 1', x.shape)
        x = self.conv_block_2(x)
        #print(f'Shape de la conv2', x.shape)
        x = self.classifier(x)
        #print(f'Shape del clasiffier', x.shape)
        return x


torch.manual_seed(42)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
CNN_model = FashionMNISTModelCNN(input_shape=1, hidden_units=10, output_shape=len(class_names)).to(device)

### Ver que es una nn.Conv2d()

torch.manual_seed(42)

### Crear batch
images = torch.randn(size=(32, 3, 64, 64))
test_image = images[0]

print(f'Image batch shape', images.shape)
print(f'Test batch shape', test_image.shape)

### Crear solo una layer Conv2d 
torch.manual_seed(42)
conv_layer = nn.Conv2d(in_channels=3,  out_channels=10, kernel_size=3, stride=1, padding=1)

### pasar la data por la conv layer

conv_output= conv_layer(test_image).unsqueeze(0)

print(conv_output.shape)

####  Ver que hay dentro de una nn.MaxPool2d()
### printear la imagen original sin usar la unsqueezed dimension
print(f'Test image original shape', test_image.shape)
print(f'Test image original con unsqueeze', test_image.unsqueeze(0).shape)

max_pool_layer = nn.MaxPool2d(kernel_size=3)
test_image_through_conv = conv_layer(test_image.unsqueeze(0))
print(f'Shape despues de pasar por la conv layer', test_image_through_conv.shape)
test_image_through_conv_maxpool = max_pool_layer(test_image_through_conv)
print(f'Shape despues de pasar por la conv layer y max pool layer', test_image_through_conv_maxpool.shape)

### Usar un truco para saber que pasa entre las layers 
torch.manual_seed(42)
model_2 = FashionMNISTModelCNN(input_shape=1, hidden_units=10, output_shape=len(class_names)).to(device)

rand_imagen_tensor = torch.randn(size=(1, 28, 28))
## pasar la imagen por el
model_2(rand_imagen_tensor.unsqueeze(0).to(device))


loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model_2.parameters(), lr=0.1)
from helper_functions import accuracy_fn
torch.manual_seed(42)
torch.cuda.manual_seed(42)

from timeit import default_timer as timer 
def print_train_time(start: float, end:float, device):
    # printea la diferencia de tiempo end y start
    total_time = end - start
    print(f'Tiempo de entrenamiento en', device, total_time, 'seconds')
    return total_time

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

from timeit import default_timer as timer
train_time_start_on_gpu = timer()

## Epocas 
epochs = 3
for epoch in tqdm(range(epochs)):
    print(f"Epoch", epoch, '\n-------')
    train_step(model=model_2, data_loader=train_dataloader, optimizer=optimizer, loss_fn=loss_fn, accuracy_fn=accuracy_fn, device=device)
    test_step(model=model_2, data_loader=test_dataloader, loss_fn=loss_fn, accuracy_fn=accuracy_fn, device=device)



train_time_end_gpu = timer()
total_train_time_model1 = print_train_time(start=train_time_start_on_gpu, end=train_time_end_gpu, device=device)



torch.manual_seed(42)
def eval_model(model: torch.nn.Module, data_loader: torch.utils.data.DataLoader, loss_fn: torch.nn.Module, accuracy):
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

model_0_results = eval_model(model=model_2, data_loader=test_dataloader, loss_fn=loss_fn, accuracy=accuracy_fn)

### Comparar los resultados del modelo con CNN y sin CNN
#### lo tengo en el otro archivo asi que me da paja lodearlo aca
## el primero fue 0.42 loss 82% acc en cpu 30 s
## el segundo fue 0.66 loss 75% acc en gpu con non lineariadad 23 s 
## el tercero fue 0.33 loss 87% acc en gpu con CNNs 35 s porque porque tiene mas layers y tarda tiempo en copiar desde cpu a gpu



### Hacer predicciones 

def make_predictions(model: torch.nn.Module, data: list, device: torch.device=device):
    preds_probs = []
    model.eval()
    with torch.inference_mode():
        for sample in data: 
            ## preparar el sample agregar una dimension y pasarlo a device
            sample = torch.unsqueeze(sample, dim=0).to(device)

            ## forward pass devuelve logits
            preds_logit = model(sample)
            pred_prob = torch.softmax(preds_logit.squeeze(), dim=0)
            preds_probs.append(pred_prob.cpu())

    ### stackear las predicciones (pred_prob) para pasar de una lista a un tensor
    return torch.stack(preds_probs)

import random 
#random.seed(42)
test_samples = []
test_lables = []

for sample, label in random.sample(list(test_data), k=9):
    test_samples.append(sample)
    test_lables.append(label)

## ver el shape de la primera muestra
print(test_samples[0].shape)

plt.imshow(test_samples[0].squeeze(), cmap="gray")
plt.title(class_names[test_lables[0]])

predicciones = make_predictions(model=model_2, data=test_samples)

## Convertir las predicciones en resultados o lables

pred_classes= predicciones.argmax(dim=1)
print(f'Son las mismas classes que las test', pred_classes)
print(f'Son las mismas classes que las test', test_lables)


plt.figure(figsize=(9, 9))
nrows=3
ncols=3
for i, sample in enumerate(test_samples):
    plt.subplot(nrows, ncols, i+1)

    plt.imshow(sample.squeeze(), cmap='gray')

    pred_label = class_names[pred_classes[i]]
    truth_label = class_names[test_lables[i]]
    title_text = f'Pred: {pred_label} Verdad: {truth_label}'

    if pred_label == truth_label: 
        plt.title(title_text, fontsize=10, c='g')
    else:
        plt.title(title_text, fontsize=10, c='r')
plt.show()


### Hacer una matriz de confunsion para evaluar mas lejos (T-shirt=shirt)
## una matriz de confusion es una forma perfecta de evaluar classification models visualmente

### Primero hay que hacer una prediccion con el modelo
## segundo hacer la matriz de confusion con torchmetrics.ConfusionMatrix
## mostrar la matriz mediante mlxtend

###  1. Predicciones con todo el todo el dataset

y_preds= []
model_2.eval()
with torch.inference_mode():
    for X, y in tqdm(test_dataloader, desc='making predictions'):
        X, y = X.to(device), y.to(device)

        y_logits =model_2(X)
        y_pred = y_logits.argmax(dim=1)
        y_preds.append(y_pred.cpu())

y_pred_tensor = torch.cat(y_preds)
print(y_pred_tensor[:10])

from torchmetrics import ConfusionMatrix
import mlxtend
from mlxtend.plotting import plot_confusion_matrix
print(f'Version de mlxtend', mlxtend.__version__)

### Confusion matrix set up y comparar predicciones con targets

confmat = ConfusionMatrix(task='multiclass', num_classes=len(class_names))
confmat_tensor = confmat(preds=y_pred_tensor, target=test_data.targets)
print('Tensor de  la matriz de confusion', confmat_tensor)

### Mostrar la confusion de matriz tensor a traves de mlxtend
fig, ax = plot_confusion_matrix(conf_mat= confmat_tensor.numpy(), class_names= class_names, figsize=(10, 7))
plt.show()

### La matriz de confusion se mide en True labels = respuestas y predicciones del modelo 
### Es por colores mientras mas oscuro y mas puntos mejor, pero hay algunas veces que el modelo piensa que es una clase pero en realidad es 
### otra porque hay algunas celdas que son mas oscuras que claras


### Ahora lo que tocaria seria guardar el modelo para cargarlo cuando queramos