import tifffile as tiff
import os
import torch
import torch.nn as nn
import monai
import monai.transforms as T
from monai.data import DataLoader, Dataset
import numpy as np
from skimage.filters import threshold_otsu



class BugDataset(Dataset):
    def __init__(self, transform=None, mode = 'train', num_samples = None):
        __dataset_name = 'BugNIST'
        __dataset_url = 'https://www.kaggle.com/competitions/bugnist2024fgvc/data'
        
        self.split_dir = 'data/train_test_split'
        self.data = []
        self.mode = mode
        self.transform = transform
        self.label_mapping = {
            'AC': 0, 'BC': 1, 'BF': 2, 'BL': 3, 'BP': 4,
            'CF': 5, 'GH': 6, 'MA': 7, 'ML': 8, 'PP': 9,
            'SL': 10, 'WO': 11
        }

        self.split = {'train' : os.path.join(self.split_dir, 'train.txt'),
                        'val' : os.path.join(self.split_dir, 'val.txt'),
                        'test' : os.path.join(self.split_dir, 'test.txt')}
        
    def load_bugNIST(self, mode = 'train', num_samples = None):
        
        with open(self.split[mode], 'r') as f:
            lines = f.readlines()
            for line in lines:
                # Label is what is between the last set of / / in the line
                label = line.split('/')[-2]
                path = line.strip()
                self.data.append((path, label))
            
            if num_samples is not None and num_samples < len(self.data):
                self.data = self.data[:num_samples]
                
                
class bugNIST2d(BugDataset):
    def __init__(self, batch_size, mode = 'train', num_samples = None):
        super().__init__()
        self.batch_size = batch_size
        self.transform = T.Compose([
                            T.RandFlip(prob=1, spatial_axis=(1,2)),
                            T.EnsureType()])
        
        self.load_bugNIST(mode=mode, num_samples = num_samples)
        
    def projection(self, image):
        # Ensure volume_data is a numpy array - if it is a tensor, convert it to numpy
        if isinstance(image, torch.Tensor):
            volume_data = image.squeeze(0)
            volume_data = volume_data.numpy()

        threshold_value = threshold_otsu(volume_data)
        enhanced_volume = np.where(volume_data > threshold_value, volume_data * 1.5, volume_data * 0.2)
        
        # Clamp values above 255 to 255
        enhanced_volume[enhanced_volume > 255] = 255

        # Maximum intensity projection along axis 1
        max_proj_axis1 = np.max(enhanced_volume, axis=1)
        max_proj_axis1 = (max_proj_axis1 - np.min(max_proj_axis1)) / (np.max(max_proj_axis1) - np.min(max_proj_axis1)) * 255

        # Maximum intensity projection along axis 2
        max_proj_axis2 = np.max(enhanced_volume, axis=2)
        max_proj_axis2 = (max_proj_axis2 - np.min(max_proj_axis2)) / (np.max(max_proj_axis2) - np.min(max_proj_axis2)) * 255

        # Maximum intensity projection along axis 0
        max_proj_axis0 = np.max(enhanced_volume, axis=0)
        max_proj_axis0 = (max_proj_axis0 - np.min(max_proj_axis0)) / (np.max(max_proj_axis0) - np.min(max_proj_axis0)) * 255

        # Pad the smaller projection to match the size of the largest
        max_proj_axis0 = np.pad(max_proj_axis0, ((64, 64), (0, 0)), 'constant', constant_values=(0, 0))
        
        # Concat the images to create images
        final_image = np.stack((max_proj_axis1, max_proj_axis2, max_proj_axis0), axis=2)
        final_tensor = torch.tensor(final_image).permute(2, 0, 1)
        
        return final_tensor

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        img_path, label_str, = self.data[idx]
        img = tiff.imread(img_path)
        X = torch.tensor(img).unsqueeze(0)
        
        if self.transform:
            X = self.transform(X)
        
        # Create projection
        X = self.projection(X)
            
        # one_hot_encode label
        label_index = self.label_mapping[label_str]
        label = torch.zeros(len(self.label_mapping))
        label[label_index] = 1
        
        return X, label
    
    def get_data_loader(self) -> DataLoader:
        data_loader_params = dict(batch_size=self.batch_size, shuffle=True, num_workers=8, 
                                    pin_memory=True)
        data_loader = DataLoader(self, **data_loader_params)
        
        return data_loader
        
                
class bugNIST3d(BugDataset):
    def __init__(self, batch_size, mode = 'train', num_samples = None):
        super().__init__()
        
        self.batch_size = batch_size
        self.transform = T.Compose([
                         T.RandFlip(prob=1, spatial_axis=(1,2))])
        
        self.load_bugNIST(mode=mode, num_samples = num_samples)
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        img_path, label_str = self.data[idx]
        img = tiff.imread(img_path)
        tensor_input = torch.tensor(img)
        
        X = tensor_input.unsqueeze(0)
        
        if self.transform:
            X = self.transform(X)
    
        # one_hot_encode label
        label_index = self.label_mapping[label_str]
        label = torch.zeros(len(self.label_mapping))
        label[label_index] = 1
        
        return X, label
    
    def get_data_loader(self) -> DataLoader:
        data_loader_params = dict(batch_size=self.batch_size, shuffle=True, num_workers=8, 
                                  pin_memory=True)
        data_loader = DataLoader(self, **data_loader_params)
        
        return data_loader




