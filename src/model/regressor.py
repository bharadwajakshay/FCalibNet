import torch.nn as nn
import torch

class transRegression(nn.Module):
    '''Translation (metres): tanh x scale. The scale is a buffer saved with the model; checkpoints from
    before it existed load with scale 1 (their training range).'''

    def __init__(self, featureLength, scale=1.0, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.register_buffer('scale', torch.tensor(float(scale)))
    
        channels = 128
    
        self.conv1 = nn.Conv1d(channels,64,kernel_size=1,padding='valid',bias=False)
        self.batchNorm1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64,32,kernel_size=1,padding='valid',bias=False)
        self.batchNorm2 = nn.BatchNorm1d(32)
        self.fc = nn.Linear(32*featureLength,3)
        self.Relu = nn.ReLU(inplace=False)
        self.tanH = nn.Tanh()
        self.avgPooling = nn.AdaptiveAvgPool3d((10,4,1))
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.batchNorm1(x)
        x = self.Relu(x)
        x = self.conv2(x)
        x = self.batchNorm2(x)
        x = self.Relu(x)
        x = torch.flatten(x,start_dim=1)
        x = self.fc(x)
        x = self.tanH(x) * self.scale

        return(x)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        state_dict.setdefault(prefix + 'scale', torch.tensor(1.0))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class rotRegression(nn.Module):
    
    def __init__(self, featureLength, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
    
        channels = 128
    
        self.conv1 = nn.Conv1d(channels,64,kernel_size=1,padding='valid',bias=False)
        self.batchNorm1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64,32,kernel_size=1,padding='valid',bias=False)
        self.batchNorm2 = nn.BatchNorm1d(32)
        self.fc = nn.Linear(32*featureLength,4)
        self.Relu = nn.ReLU(inplace=False)
        self.tanH = nn.Tanh()
        self.avgPooling = nn.AdaptiveAvgPool3d((10,4,1))
        
        self.scale = 10

    def forward(self, x):
        x = self.conv1(x)
        x = self.batchNorm1(x)
        x = self.Relu(x)
        x = self.conv2(x)
        x = self.batchNorm2(x)
        x = self.Relu(x)
        x = torch.flatten(x,start_dim=1)
        x = self.fc(x)
        x = self.tanH(x)
        
        # Scale the tensor
        x = x * self.scale
        
        return(x)