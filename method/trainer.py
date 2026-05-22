import numpy as np
import torch
import torch.nn as nn
import wandb
from torch.autograd import Variable


class ResNetTraining(nn.Module):
    
    def __init__(self, model):
        super(ResNetTraining, self).__init__()
        self.model = model.float()
        self.loss_fn = nn.CrossEntropyLoss() # classification
        self.class_names = ['AC', 'BC', 'BF', 'BL', 'BP', 'CF', 'GH', 'MA', 'ML', 'PP', 'SL', 'WO']
        
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
            
    def forward(self, data):
        output = self.model.forward(data)
        
        return output

    def train_loop(self, epoch, train_loader, optimizer):
        
        print_freq = 25
        avg_loss = 0
        correct = 0
        total = 0
        
        for i, (x, y) in enumerate(train_loader):
            
            x = x.float().to(self.device)
            y = y.to(self.device)
            
            # Forward -> Backward -> Step
            optimizer.zero_grad()
            outputs = self.model(x)
            loss = self.loss_fn(outputs, y) 
            loss.backward()
            optimizer.step()
            
            # Print stats
            _, y_pred = torch.max(outputs.data, 1)
            total += y.size(0)
            correct += (y_pred == torch.max(y, 1)[1]).sum().item()
            avg_loss = avg_loss + loss.item()

            if i % print_freq == 0 and i != 0:
                print('Epoch {:d} | Batch {:d}/{:d} | Train Loss {:2f} | Train Accuracy {:.2f}%'.format(epoch, i, len(train_loader),
                                                                        avg_loss / float(i + 1), 100 * correct / total))
                wandb.log({"train loss": avg_loss / float(i + 1)})
        
        avg_loss = avg_loss / len(train_loader)  
        avg_acc = 100 * correct/total
        print('Mean Training Accuracy {:.2f}% | Mean Training Loss {:2f}'.format(100 * correct/total, avg_loss))
         
        return avg_acc
                
        
    def test_loop(self, test_loader, record=None, return_std=False, return_cm=False):
        
        correct = 0
        total = 0
        
        val_loss = 0
        acc_all = []
        ground_truth = []
        predicted = []

        iter_num = len(test_loader)
        with torch.no_grad():
            for i, (x, y) in enumerate(test_loader):
                
                x = x.float().to(self.device)
                y = y.to(self.device)
                
                # apply model
                outputs = self.model(x)
                loss = self.loss_fn(outputs, torch.max(y, 1)[1])

                # correct predictions
                _, y_pred = torch.max(outputs.data, 1)
                total += y.size(0)
                
                correct += (y_pred == torch.max(y, 1)[1]).sum().item()
                
                ground_truth.extend(torch.max(y, 1)[1].cpu().numpy())
                predicted.extend(y_pred.cpu().numpy())
                
                val_loss += loss.item()
                
                acc_all.append(100 * correct / total)
                wandb.log({"val loss": val_loss / float(i + 1)})
        
        
        val_loss = val_loss / iter_num  
        acc_mean = acc_all[-1]
        acc_std = np.std(acc_all)
        
        print('Accuracy = {:.2f}% +- {:.2f}% | Loss = {:2f} \n'.format(acc_mean, 1.96 * acc_std / np.sqrt(iter_num), val_loss))

        if return_std:
            return acc_mean, acc_std
        
        if return_cm:
            return acc_mean, acc_std, ground_truth, predicted
    
        return acc_mean   
    
            

