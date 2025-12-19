import torch
import torch.nn as nn
from torch_geometric.nn import SAGPooling, TransformerConv
from torch_geometric.nn import global_mean_pool as gap, global_max_pool as gmp


class Graph_Transformer(nn.Module):
    def __init__(self, input_dim, num_heads, hidden_dim):
        super(Graph_Transformer, self).__init__()
        #  multi-head self-attention
        self.graph_conv = TransformerConv(input_dim, input_dim//num_heads, num_heads)
        self.lin_out = nn.Linear(input_dim, input_dim)

        # feed forward network
        self.ln1 = nn.LayerNorm(input_dim)
        self.ln2 = nn.LayerNorm(input_dim)
        self.lin1 = nn.Linear(input_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, input_dim)
        self.act = nn.ReLU()

    def forward(self, x, edge_index):
        #  multi-head self-attention
        out1 = self.lin_out(self.graph_conv(x, edge_index))

        # feed forward network
        out2 = self.ln1(out1 + x)
        out3 = self.lin2(self.act(self.lin1(out2)))
        out4 = self.ln2(out3 + out2)

        return out4

class Inter_Graphformer(nn.Module):
    def __init__(self, input_dim, num_heads, hidden_dim, ratio=0.8):
        super(Inter_Graphformer, self).__init__()
        
        self.conv1 = Graph_Transformer(hidden_dim, num_heads, hidden_dim)
        self.pool1 = SAGPooling(hidden_dim, ratio)
        self.conv2 = Graph_Transformer(hidden_dim, num_heads, hidden_dim)
        self.pool2 = SAGPooling(hidden_dim, ratio)
        self.conv3 = Graph_Transformer(hidden_dim, num_heads, hidden_dim)
        self.pool3 = SAGPooling(hidden_dim, ratio)
        self.lin1 = nn.Linear(input_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim*2, hidden_dim)
        self.lin3 = nn.Linear(hidden_dim, hidden_dim)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.act = nn.ReLU()

    def forward(self, graph_data,device):
        graph_data=graph_data.to(device)

        x, edge_index, batch = graph_data.x.to(torch.float32), graph_data.edge_index, graph_data.batch#torch.Size([1854, 128])orch.Size([2, 237312]) 1854

   
        x = self.lin1(x)

        x = self.conv1(x, edge_index)
        x, edge_index, _, batch, perm, score = self.pool1(x, edge_index, None, batch)
        x1 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)

        x = self.conv2(x, edge_index)
        x, edge_index, _, batch, perm, score = self.pool2(x, edge_index, None, batch)
        x2 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)

        x = self.conv3(x, edge_index)
        x, edge_index, _, batch, perm, score = self.pool3(x, edge_index, None, batch)
        x3 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)

        # multi-level features from read out layers
        x_feature = x1 + x2 + x3

        x_out = self.act(self.bn(self.lin2(x_feature)))
        x_out = self.act(self.bn(self.lin3(x_out)))

     
        


        return x_out


