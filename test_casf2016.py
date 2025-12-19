
# %%
import os
os.environ['CUDA_VISIBLE_DEVICES'] = "0"
import torch
import metrics
import pandas as pd
from graph_constructor1 import GraphDataset, collate_fn
import numpy as np
from utils import *
from model1 import AtomBind
from torch.utils.data import DataLoader
import warnings
import torch
import pandas as pd
warnings.filterwarnings('ignore')


# %%
def test(model, dataloader, device,criterion):
    model.eval()

    losses = []
    outputs = []
    targets = []
    for data in dataloader:
        bg, label, vina, llm, llm_batch, plm, plm_batch = data
        bg, label, vina, llm, llm_batch, plm, plm_batch = bg.to(device), label.to(device), vina.to(device), llm.to(device), llm_batch.to(device), plm.to(device), plm_batch.to(device)
        
        with torch.no_grad():
            y_pred = model(bg, vina, llm, llm_batch, plm, plm_batch).squeeze()
        y_true = label.float().squeeze()
        
        assert y_pred.shape == y_true.shape
        loss = criterion(y_pred,y_true).cuda()
        losses.append(loss.item())
        outputs.append(y_pred.cpu().detach().numpy().reshape(-1))
        targets.append(y_true.cpu().detach().numpy().reshape(-1))

    targets = np.concatenate(targets).reshape(-1)
    outputs = np.concatenate(outputs).reshape(-1)
        
    evaluation = {
        'c_index': metrics.c_index(targets, outputs),
        'RMSE': metrics.RMSE(targets, outputs),
        'MAE': metrics.MAE(targets, outputs),
        'SD': metrics.SD(targets, outputs),
        'CORR': metrics.CORR(targets, outputs),}
    ml=np.mean(losses)  


    return ml, evaluation,outputs,targets

if __name__ == '__main__':

    device = torch.device('cuda:0')
    model_path = '/root/hsy/AtomBind/train/plm-llm10/rs/model.pt'
    #model_path = '/root/hsy/AtomBind/train/plm-llm10/rs/model_finally.pt'
  
    test_df = pd.read_csv('/root/hsy/AtomBind/dataset/casf2016_aff.csv')
    test_set = GraphDataset( test_df, dis_threshold=5.)
    test_loader = DataLoader(test_set, batch_size=8, shuffle=False, collate_fn=collate_fn, num_workers=8)
 

    model =  AtomBind()
    """ checkpoint = torch.load(model_path,map_location=device)
    model.load_state_dict(checkpoint['model'])  """

    model.load_state_dict(torch.load(model_path))
    model.to(device)
   

    criterion = torch.nn.MSELoss()
    ml, evaluation,outputs,targets = test(model, test_loader, device, criterion)

    f = pd.DataFrame()
    f=f.assign(real=targets,predicted=outputs)
    f.to_csv(f'/root/hsy/AtomBind/train/plm-llm10/rs/test_casf2016.csv')  

    print(evaluation)



