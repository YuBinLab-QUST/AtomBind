import torch.nn as nn
import dgl.nn.pytorch as dglnn
import torch
from GTN import Inter_Graphformer
from VAE import Intra_VAE
from EGNN import Intra_EGNN
from Line_Graph import convert_to_line_graph
from torch_geometric.data import Data
import numpy as np
import torch_geometric.transforms as T
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool as gap, global_max_pool as gmp

class AtomBind(nn.Module):
    def __init__(self, node_feat_size=55, edge_feat_size1=21, edge_feat_size2=11, hidden_dim=128):
        super(AtomBind, self).__init__()

        self.lin_node_l2l = nn.Linear(node_feat_size, hidden_dim)
        self.lin_node_p2p = nn.Linear(node_feat_size, hidden_dim)
        self.lin_edge_l2l = nn.Linear(edge_feat_size1, hidden_dim)
        self.lin_edge_p2p = nn.Linear(edge_feat_size1, hidden_dim)
        self.lin_edge_l2p = nn.Linear(edge_feat_size2, hidden_dim)
        self.lin_edge_p2l = nn.Linear(edge_feat_size2, hidden_dim)

        
        self.lin_llm = nn.Sequential(
            nn.Linear(384, hidden_dim),
            nn.LeakyReLU(), 
            )
        self.lin_plm = nn.Sequential(
            nn.Linear(1280, hidden_dim*2),
            nn.LeakyReLU(), 
            nn.Linear(hidden_dim*2, hidden_dim)
            )

        #self.lin_llm = nn.Linear(384, hidden_dim)
        #self.lin_plm = nn.Linear(1280, hidden_dim)

        self.intra_egnn = Intra_EGNN(input_dim=hidden_dim, hidden_dim=hidden_dim, edge_feat_size1=edge_feat_size1, 
                                     edge_feat_size2=hidden_dim, num_head=8)
        self.intra_vgae = Intra_VAE(input_dim=hidden_dim, hidden_dim=hidden_dim, num_heads=8)
        
        self.inter_graphformer = Inter_Graphformer(input_dim=edge_feat_size2, num_heads=8, hidden_dim=hidden_dim)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim*3 + 6, hidden_dim*2),
            nn.PReLU(),
            nn.Linear(hidden_dim*2, 1),
        )

        self.sum_pool = dglnn.SumPooling()
        self.avg_pool = dglnn.AvgPooling()
        self.max_pool = dglnn.MaxPooling()

    def forward(self, bg, vina, llm, llm_batch, plm, plm_batch):
        device = torch.device('cuda:0')
        bg = bg.to(device)
        edge_types = ['inter_l2p', 'intra_l', 'inter_p2l', 'intra_p']
        l2p, l2l, p2l, p2p = [bg.edge_type_subgraph((i,)) for i in edge_types] 

        llm_l2l = self.lin_llm(llm)
        v_l2l = self.lin_node_l2l(l2l.ndata['h'])

        e_l2l = self.lin_edge_l2l(l2l.edata['e'])
        c_l2l = l2l.ndata['c']
        edge_index_l2l = l2l.adjacency_matrix().indices()
        l2l_node_batch = bg.batch_num_nodes('ligand')
        l2l_num_nodes = l2l.number_of_nodes()
        l2l_node_batch_list=[]
        
        for i in range(len(l2l_node_batch)):
            l2l_node_batch_list.extend([i] * l2l_node_batch[i])
        l2l_node_batch_list = torch.tensor(np.array(l2l_node_batch_list)).to(device)
        llm_batch_list=[]
        for i in range(len(llm_batch)):
            llm_batch_list.extend([i] * llm_batch[i])
        llm_batch_list = torch.tensor(np.array(llm_batch_list)).to(device)

        plm_p2p = self.lin_plm(plm)
        v_p2p = self.lin_node_p2p(p2p.ndata['h'])
        e_p2p = self.lin_edge_p2p(p2p.edata['e'])
        c_p2p = p2p.ndata['c']
        edge_index_p2p = p2p.adjacency_matrix().indices()
        p2p_node_batch = bg.batch_num_nodes('pocket')
        p2p_num_nodes = p2p.number_of_nodes()
        p2p_node_batch_list=[]
        for i in range(len(p2p_node_batch)):
            p2p_node_batch_list.extend([i] * p2p_node_batch[i])
        p2p_node_batch_list = torch.tensor(np.array(p2p_node_batch_list)).to(device)
        plm_batch_list=[]
        for i in range(len(plm_batch)):
            plm_batch_list.extend([i] * plm_batch[i])
        plm_batch_list = torch.tensor(np.array(plm_batch_list)).to(device)



        e_l2p_init = self.lin_edge_l2p(l2p.edata['e'])
        edge_index_l2p = l2p.adjacency_matrix().indices()
        l2p_edge_batch = bg.batch_num_edges('inter_l2p')

        
        e_p2l_init = self.lin_edge_p2l(p2l.edata['e'])
        edge_index_p2l = p2l.adjacency_matrix().indices()
        p2l_edge_batch = bg.batch_num_edges('inter_p2l')


        #line graph  跑不动
        line_graph_p2l = convert_to_line_graph(p2l, l2p)
        line_graph_l2p = convert_to_line_graph(l2p, p2l) 

    
        

        #graph diffusion
        line_graph_l2p_data = graph_diff(line_graph_l2p, l2p_edge_batch, alpha=0.05, k=128)
        line_graph_p2l_data = graph_diff(line_graph_p2l, p2l_edge_batch, alpha=0.05, k=128) 

    
        


        #GTN
        fea_p2l = self.inter_graphformer(line_graph_p2l_data, device)
        fea_l2p = self.inter_graphformer(line_graph_l2p_data, device) 
    

        fea_inter = fea_p2l + fea_l2p

        #VGAE
        fea_l2l = self.intra_vgae(v_l2l, e_l2l, edge_index_l2l)

        fea_p2p = self.intra_vgae(v_p2p, e_p2p, edge_index_p2p)

        #EGNN
        fea_l2l, _, _, _ = self.intra_egnn(fea_l2l, e_l2l, edge_index_l2l, c_l2l, l2l_node_batch,device)
        fea_p2p, _, _, _ = self.intra_egnn(fea_p2p, e_p2p, edge_index_p2p, c_p2p, p2p_node_batch,device) 


        fea_llm = gap(llm_l2l, llm_batch_list) + gmp(llm_l2l, llm_batch_list)
        fea_plm = gap(plm_p2p, plm_batch_list) + gmp(plm_p2p, plm_batch_list)

        fea_p2p = gap((fea_p2p + v_p2p), p2p_node_batch_list) + fea_plm
        fea_l2l = gap((fea_l2l + v_l2l), l2l_node_batch_list) + fea_llm    
        

        fea = torch.cat((fea_p2p, fea_l2l, fea_inter, vina), dim=-1)     
    

        #FC
        pkd = self.classifier(fea)


        return pkd 






def graph_diff(g, batch, alpha, k):

    v = g.ndata['e']
    edge_index = g.adjacency_matrix().indices()
    num_nodes =  g.number_of_nodes()
   

   
    batch_list=[]
    for i in range(len(batch)):
        batch_list.extend([i]*2 * batch[i])
    batch_list = torch.tensor(np.array(batch_list))#1854



    transform = T.GDC(
        self_loop_weight=None,
        normalization_in='sym',
        normalization_out='col',
        diffusion_kwargs=dict(method='ppr', alpha=alpha),
        sparsification_kwargs=dict(method='topk', k=k, dim=0),
        exact=True,
        )
    data = Data(x=v, edge_index=edge_index, num_nodes=num_nodes, edge_weight=None)
    data_= transform(data)
    
    graph_diff_data = Data(x=data_.x, edge_index=data_.edge_index, batch=batch_list)

    return graph_diff_data

