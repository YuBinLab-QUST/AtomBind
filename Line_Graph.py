import dgl,torch
import numpy as np

def convert_to_line_graph(g1,g2):

    x, y = g1.adjacency_matrix().shape

    edge_features1 = g1.edata['e']
    edge_features2 = g2.edata['e']
    edge_features =  torch.cat((edge_features1, edge_features2), dim=0) 

    edge_index1 = g1.adjacency_matrix().indices()
    edge_index2 = g2.adjacency_matrix().indices()
    edge_index2_new = edge_index2
    edge_index2_new[0] += x
    edge_index2_new[1] += y

    new_edge_index = torch.cat((edge_index1, edge_index2_new), dim=1)



    new_graph = dgl.graph((new_edge_index[0],new_edge_index[1]), num_nodes=x+y)

    new_graph.edata['e'] = torch.tensor(edge_features)
    new_line_graph = dgl.line_graph(new_graph,backtracking=True,shared=True)
    return new_line_graph




