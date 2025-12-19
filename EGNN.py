import math
import torch
from torch import nn
from torch_geometric.nn import GraphNorm
from torch_geometric.utils import softmax
from torch_scatter import scatter
import numpy as np

class Intra_EGNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, edge_feat_size1, edge_feat_size2, num_head, drop_rate=0.2):
        super().__init__()
        assert hidden_dim % num_head == 0
        self.num_head = num_head # 4
        self.dh = hidden_dim // num_head # 32
        self.hidden_dim = hidden_dim # 12

        self.node_init = nn.Linear(input_dim, hidden_dim)

        self.q_layer = nn.Linear(input_dim, hidden_dim)
        self.k_layer = nn.Linear(input_dim, hidden_dim)
        self.v_layer = nn.Linear(input_dim, hidden_dim)
        self.m_layer = nn.Sequential(
            nn.Linear(hidden_dim+1, hidden_dim),
            nn.Dropout(p=drop_rate),
            nn.LeakyReLU(), 
            nn.Linear(hidden_dim, hidden_dim)
            )
        self.m2f_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(p=drop_rate))
        self.e_layer = nn.Sequential(
            nn.Linear(hidden_dim, edge_feat_size2),
            nn.Dropout(p=drop_rate))
        self.gate_layer = nn.Sequential(
            nn.Linear(3*hidden_dim, hidden_dim),
            nn.Dropout(p=drop_rate))
        self.layer_norm_1 = GraphNorm(hidden_dim)
        self.layer_norm_2 = GraphNorm(hidden_dim)
        self.fin_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(p=drop_rate),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, hidden_dim)
            )
        self.update_layer = coords_update(dim_dh=self.dh, num_head=num_head, drop_rate=drop_rate)
    
    def forward(self, node_s, edge_s, edge_index, total_pos, batch, device, update_pos=False):
    

        batch_list=[]
        for i in range(len(batch)):
            batch_list.extend([i] * batch[i])
        batch_list = torch.tensor(np.array(batch_list)).to(device)

        q_ = self.q_layer(node_s)
        k_ = self.k_layer(node_s)
        v_ = self.v_layer(node_s)
        node_s = self.node_init(node_s)
        # message passing
        m_ij = torch.cat([edge_s, 
        torch.pairwise_distance(total_pos[edge_index[0]], total_pos[edge_index[1]]).unsqueeze(dim=-1)*0.1], dim=-1)



        m_ij = self.m_layer(m_ij.to(torch.float32))
        k_ij = k_[edge_index[1]] * m_ij
   
        a_ij = ((q_[edge_index[0]] * k_ij)/math.sqrt(self.dh)).view((-1, self.num_head, self.dh))
      
        w_ij = softmax(torch.norm(a_ij, p=1, dim=2), index=edge_index[0]).unsqueeze(dim=-1)
       
        # update node and edge embeddings [2498, 8, 1] 
        node_s_new = self.m2f_layer(scatter(w_ij*v_[edge_index[1]].view((-1, self.num_head, self.dh)), index=edge_index[0], reduce='sum', dim=0).view((-1, self.hidden_dim)))
 
        
        
        edge_s_new = self.e_layer(a_ij.view((-1, self.hidden_dim)))

   
        g = torch.sigmoid(self.gate_layer(torch.cat([node_s_new, node_s, node_s_new-node_s], dim=-1)))
    
        node_s_new = self.layer_norm_1(g*node_s_new+node_s, batch_list)
        node_s_new = self.layer_norm_2(g*self.fin_layer(node_s_new)+node_s_new, batch_list)
        # update coords
        if update_pos:
            total_pos = self.update_layer(a_ij, total_pos, edge_index)
        return node_s_new, edge_s_new, edge_index, total_pos


class coords_update(nn.Module):
    def __init__(self, dim_dh, num_head, drop_rate=0.2):
        super().__init__()
        self.num_head = num_head
        self.attention2deltax = nn.Sequential(
            nn.Linear(dim_dh, dim_dh // 2),
            nn.Dropout(p=drop_rate),
            nn.LeakyReLU(),
            nn.Linear(dim_dh // 2, self.num_head)
        )
        self.weighted_head_layer1 = nn.Linear(num_head, 1, bias=False)
        self.weighted_head_layer2 = nn.Linear(num_head, 3, bias=False)

    def forward(self, a_ij, coords, edge_index):

        i, j = edge_index
        delta_x = coords[i] - coords[j]
        delta_x = delta_x / (torch.norm(delta_x, p=2, dim=-1).unsqueeze(dim=-1) + 1e-6)
        delta_x = delta_x * self.weighted_head_layer2(self.weighted_head_layer1(self.attention2deltax(a_ij)).squeeze(dim=2))
        delta_x = scatter(delta_x, index=i, reduce='sum', dim=0)
        coords += delta_x
        return coords



