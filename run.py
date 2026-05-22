import os
import hydra
import wandb
from hydra.utils import instantiate
from math import ceil
from omegaconf import OmegaConf
from prettytable import PrettyTable
import numpy as np
import torch
import random
from utils.io_utils import get_resume_file, hydra_setup, fix_seed, model_to_dict, opt_to_dict, get_model_file
from dataset.bugNIST import *
import time
import sys 
import logging
logging.basicConfig(level=logging.DEBUG)
sys.path.append('')
WANDB_API_KEY = WANDB_API_KEY
wandb.login(key = WANDB_API_KEY)
 

def initialize_dataset_model(cfg):
    # Instantiate train and val dataset as specified in dataset config under model_2d or model_3d
    if cfg.method.type == "2d":
        train_dataset = instantiate(cfg.dataset.model_2d, batch_size=cfg.batch_size, mode='train', num_samples = cfg.num_samples_train)
        val_dataset = instantiate(cfg.dataset.model_2d, batch_size=cfg.batch_size, mode='val', num_samples = cfg.num_samples_val)
    elif cfg.method.type == "3d":
        print(cfg.dataset.model_3d)
        train_dataset = instantiate(cfg.dataset.model_3d, batch_size=cfg.batch_size, mode='train', num_samples = cfg.num_samples_train)
        val_dataset = instantiate(cfg.dataset.model_3d, batch_size=cfg.batch_size, mode='val', num_samples = cfg.num_samples_val)
    else:
        raise ValueError(f"Type != '2d', '3d': {cfg.method.type}")
    
    train_loader = train_dataset.get_data_loader()
    val_loader = val_dataset.get_data_loader()

    # Instantiate model as specified in architecture config
    if cfg.architecture.name == "ResNet18":
        architecture = instantiate(cfg.architecture.ResNet18, spatial_dims=cfg.method.spatial_dims, n_input_channels=cfg.method.n_channels)
    elif cfg.architecture.name == "ResNet34":
        architecture = instantiate(cfg.architecture.ResNet34, spatial_dims=cfg.method.spatial_dims, n_input_channels = cfg.method.n_channels)
    elif cfg.architecture.name == "ResNet50":
        architecture = instantiate(cfg.architecture.ResNet50, spatial_dims=cfg.method.spatial_dims, n_input_channels = cfg.method.n_channels)
    else:
        raise ValueError(f"Type != 'ResNet18', 'ResNet34', 'ResNet50': {cfg.name}")

    
    model = instantiate(cfg.method.cls, architecture)

    if torch.cuda.is_available():
        model = instantiate(cfg.method.cls, architecture).to(torch.device("cuda"))

    return train_loader, val_loader, model


@hydra.main(version_base=None, config_path='conf', config_name='main')  
def run(cfg):
    print(OmegaConf.to_yaml(cfg, resolve=True))
    
    if "name" not in cfg.exp:
        raise ValueError("The 'exp.name' argument is required!")

    if cfg.mode not in ["train", "test"]:
        raise ValueError(f"Unknown mode: {cfg.mode}")
    
    fix_seed(cfg.exp.seed)
    
    train_loader, val_loader, model = initialize_dataset_model(cfg)
    
    if cfg.mode == "train":
        model, _, _ = train(train_loader, val_loader, model, cfg)
        
    results = []
    print("Checkpoint directory:", cfg.checkpoint.dir)
    
    acc_mean_test, acc_std_test = test(cfg, model)
    
    results = [["test", acc_mean_test, acc_std_test]]

    print(f"Results logged to ./checkpoints/{cfg.exp.name}/results.txt")

    table = wandb.Table(data=results, columns=["evaluation", "acc_mean", "acc_std"])
    wandb.log({"eval_results": table})

    display_table = PrettyTable(["evaluation", "acc_mean", "acc_std"])
    for row in results:
        display_table.add_row(row)
        
    print(display_table)
    

def train(train_loader, val_loader, model, cfg):
    cfg.checkpoint.time = time.strftime('%Y%m%d_%H%M%S', time.localtime())

    cp_dir = os.path.join(cfg.checkpoint.dir, cfg.checkpoint.time)
    
    if not os.path.isdir(cp_dir):
        os.makedirs(cp_dir)
    wandb.init(project=cfg.wandb.project, entity=cfg.wandb.entity, config=OmegaConf.to_container(cfg, resolve=True),
            group=cfg.exp.name, settings=wandb.Settings(start_method="thread"), mode=cfg.wandb.mode)
    wandb.define_metric("*", step_metric="epoch")
    
    
    optimizer = instantiate(cfg.optimizer_cls, params=model.parameters())

    print("Model Architecture:")
    print(model)
    wandb.config.update({"model_details": model_to_dict(model)})


    print("Optimizer:")
    print(optimizer)
    wandb.config.update({"optimizer_details": opt_to_dict(optimizer)})
    
    max_acc = -1
    avg_acc_train = []
    avg_acc_val = []

    for epoch in range(cfg.method.epoch):
        wandb.log({'epoch': epoch})
        model.train()
        acc_train = model.train_loop(epoch, train_loader, optimizer)
        avg_acc_train.append(acc_train)

        if epoch % cfg.exp.val_freq == 0:
            model.eval()
            acc, _, ground_truth, predicted = model.test_loop(val_loader, return_cm = True)
            avg_acc_val.append(acc)
            wandb.log({'acc/val': acc})

            if acc > max_acc:
                print("best model! save...")
                max_acc = acc
                outfile = os.path.join(cp_dir, 'best_model.tar')
                torch.save({'epoch': epoch, 'state': model.state_dict()}, outfile)
                
            wandb.log({f"conf_mat_val_epoch:{epoch}" : wandb.plot.confusion_matrix(probs=None,
                    y_true=ground_truth, preds=predicted,
                    class_names=model.class_names)})

        if epoch % cfg.exp.save_freq == 0:
            outfile = os.path.join(cp_dir, '{:d}.tar'.format(epoch))
            torch.save({'epoch': epoch, 'state': model.state_dict()}, outfile)
            
    return model, avg_acc_train, avg_acc_val


def test(cfg, model):
    if cfg.method.type == "2d":
        test_dataset = instantiate(cfg.dataset.model_2d, batch_size=cfg.batch_size, mode='test', num_samples = cfg.num_samples_test)
    elif cfg.method.type == "3d":
        test_dataset = instantiate(cfg.dataset.model_3d, batch_size=cfg.batch_size, mode='test', num_samples = cfg.num_samples_test)


    test_loader = test_dataset.get_data_loader()

    model_file = get_model_file(cfg)

    model.load_state_dict(torch.load(model_file)['state'])
    model.eval()
        
    
    acc_mean, acc_std, ground_truth, predicted  = model.test_loop(test_loader, return_cm=True)
    
    wandb.log({"conf_mat_test_dataset" : wandb.plot.confusion_matrix(probs=None,
                        y_true=ground_truth, preds=predicted,
                        class_names=model.class_names)})


    with open(f'./checkpoints/{cfg.exp.name}/results.txt', 'a') as f:
        timestamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
        exp_setting = '%s-%s-%s' % (
            cfg.dataset.name, cfg.model, cfg.method.name)

        acc_str = '%4.2f%% +- %4.2f%%' % (acc_mean, 1.96 * acc_std)
        f.write('Time: %s, Setting: %s, Test Acc: %s, Model: %s \n' % (timestamp, exp_setting, acc_str, model_file))

    return acc_mean, acc_std


    
if __name__ == '__main__':
    hydra_setup()
    run()
    wandb.finish()
    
