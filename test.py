import os
import torch, torchvision
from torchvision import transforms
import dataset, engine, utils
from torchinfo import summary
from model import ImagenetModel
import hydra
import torch.nn as nn
# define our simple single neuron network
class SingleNeuron(nn.Module):
    # notice that we inherit from nn.Module
    def __init__(self, input_dim):
        super(SingleNeuron, self).__init__()
        # here we initialize the building blocks of our network
        # single neuron is just one linear (fully-connected) layer
        self.fc = nn.Linear(input_dim, 1) 
        # non-linearity: the sigmoid function for binary classification
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # here we define what happens to the input x in the forward pass
        # that is, the order in which x goes through the building blocks
        # in our case, x first goes through the signle neuron and then activated with sigmoid
        return self.sigmoid(self.fc(x))

@hydra.main(version_base=None, config_path="conf", config_name="imagenet")
def test(cfg):
    a=SingleNeuron(2)
    print(next(a.parameters()))
if __name__ == '__main__':
    test()