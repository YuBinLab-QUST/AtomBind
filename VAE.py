import torch
import math
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch_geometric.nn import GCNConv,GATConv, GINConv , global_max_pool ,MLP,global_add_pool

class Intra_VAE(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_heads, dropout=0.2):
        super(Intra_VAE, self).__init__()

        self.gat1 = GATConv(input_dim, hidden_dim, heads=num_heads, dropout=dropout)
        self.gat2 = GATConv(hidden_dim*num_heads, hidden_dim, dropout=dropout)
        self.gcn = GCNConv(hidden_dim, hidden_dim)

        self.MP = nn.AdaptiveMaxPool1d(1)
        self.AP = nn.AdaptiveAvgPool1d(1)

        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

        self.layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )


    def reparametrize(self, mean, logvar):
        std = logvar.mul(0.5).exp_()
        eps = torch.cuda.FloatTensor(std.size()).normal_(0, 0.1)
        eps = Variable(eps)
        return eps.mul(std).add_(mean)

    def forward(self, v, e, edge_index):

        x = self.gat1(v, edge_index, e)
        x = self.relu(x)
        x = self.gat2(x, edge_index, e)
        x = self.relu(x)
        x = x + v

        e = (self.MP(e) + self.AP(e)).squeeze()


        x1 = self.gcn(x, edge_index, e)
        x2 = self.gcn(x, edge_index, e)
        att = torch.sigmoid(x1 + x2)

        output = x * att + v

        output1 = self.layer(output)
        output2 = self.layer(output)

        output = self.reparametrize(output1, output2)
        output = self.layer(output)
        return output


