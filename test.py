import dataset.bugNIST as bugnist

import hydra
import wandb
from hydra.utils import instantiate
from math import ceil
from omegaconf import OmegaConf
from prettytable import PrettyTable
import numpy as np
import torch
import random
from model.resnet import *
import torch.optim as optim
import torch.nn as nn
from methods.trainer import ResNetTraining


device = torch.device("cuda" if torch.cuda.is_available() 
                      else "cpu")



def train(train_loader, val_loader, model):


    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    print("Model Architecture:")
    print(model)

    print("Optimizer:")
    print(optimizer)


    max_acc = -1
    val_freq = 1

    for epoch in range(10):
        #wandb.log({'epoch': epoch})
        model.train()
        model.train_loop(epoch, train_loader, optimizer)

        if epoch % val_freq == 0:
            model.eval()
            acc = model.test_loop(val_loader)
            print(f"Epoch {epoch}: {acc:.2f}")

            if acc > max_acc:
                print("best model! save...")
                max_acc = acc

    return model


train_dataset = bugnist.bugNIST2d(mode='val', batch_size=4)
val_dataset = bugnist.bugNIST2d(mode='test', batch_size=4)

train_loader = train_dataset.get_data_loader()
val_loader = val_dataset.get_data_loader()

model = ResNetTraining(model = resnet18())

learning_rate = 1e-3

optimizer = optim.Adam(model.parameters(), lr=learning_rate)

if __name__ == '__main__':
    model.test_loop(val_loader)
