import torch
import torch.nn as nn


class DACnet(nn.Module):
    '''
    This is a simple neural network for tabular data. This isn't the model
    architecture used in the official paper, but just take note of the
    restraint layers. You can use any model architecture you look, as long
    as you implement the restraints.
    '''
    def __init__(
        self,
        num_features: int,
        num_clusters: int,
        dropout: float = 0.,
        random_seed: int = 0,
    ):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(num_features, 16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Dropout1d(dropout),
            nn.Linear(16, num_clusters),
        )
        self.restraint_a = lambda x: torch.exp(x - torch.max(x, dim=1, keepdim=True).values)
        self.restraint_b = lambda x: x / torch.sqrt(torch.sum(torch.square(x), dim=1, keepdim=True))
        self.initialize_weights(random_seed)

    def forward(self, x: torch.tensor):
        x = self.classifier(x)
        x = self.restraint_a(x)
        x = self.restraint_b(x)
        return x

    def initialize_weights(self, random_seed: int = 0):
        torch.manual_seed(random_seed)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain('relu'))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
