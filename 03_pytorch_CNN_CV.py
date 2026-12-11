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
            ),
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(in_channels= hidden_units, out_channels=hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels= hidden_units, out_channels=hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        ),
        self.classifier = nn.Sequential(nn.Flatten(),
                                        nn.Linear(in_features=hidden_units*0, out_features=output_shape))


        def forward(self, x):
            x = self.conv_block_1(x)
            print(x.shape)
            x = self.conv_block_2(x)
            print(x.shape)
            x = self.classifier(x)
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













