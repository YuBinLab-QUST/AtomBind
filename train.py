

import os
import pandas as pd
import numpy as np

import torch
from torch.utils.data import DataLoader
import dgl          
from tqdm.auto import tqdm
from IPython.display import clear_output
from graph_constructor import GraphDataset, collate_fn
from model import AtomBind
import metrics
import datetime
import pytz

current_time = datetime.datetime.now()
timezone = pytz.timezone('Asia/Shanghai')
current_time = current_time.astimezone(timezone)
time_string = current_time.strftime("%Y-%m-%d_%H-%M-%S")

seed = np.random.randint(2021, 2022) ##random
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.manual_seed(seed)
np.random.seed(seed)


def train(model, train_loader_compound, criterion, optimizer,epoch,device):
    model.train()
    tbar = tqdm(train_loader_compound, total=len(train_loader_compound))
    losses = []
    outputs = []
    targets = []
    for i, data in enumerate(tbar):

        bg, label, vina, llm, llm_batch, plm, plm_batch = data
        bg, label, vina, llm, llm_batch, plm, plm_batch = bg.to(device), label.to(device), vina.to(device), llm.to(device), llm_batch.to(device), plm.to(device), plm_batch.to(device)
        


        y_pred = model(bg, vina, llm, llm_batch, plm, plm_batch).squeeze()
        y_true = label.float().squeeze()
        
        assert y_pred.shape == y_true.shape
        loss = criterion(y_pred,y_true).cuda()
        loss.backward()
        optimizer.step()    
        optimizer.zero_grad()     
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
    m_losses=np.mean(losses)
    
    return m_losses,evaluation

def valid(model, valid_loader_compound, criterion,device):
    model.eval()
    losses = []
    outputs = []
    targets = []
    tbar = tqdm(valid_loader_compound, total=len(valid_loader_compound))
    for i, data in enumerate(tbar):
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
    
    return ml, evaluation

def main():
    device = torch.device('cuda:0')


    
    train_df = pd.read_csv('/root/hsy/AtomBind/dataset/train_aff.csv')
    valid_df = pd.read_csv('/root/hsy/AtomBind/dataset/val_aff.csv')

    train_set = GraphDataset(train_df,dis_threshold=5.)
    valid_set = GraphDataset(valid_df,dis_threshold=5.)
    
    train_loader = DataLoader(train_set, batch_size=8, shuffle=True, collate_fn=collate_fn, num_workers=8,pin_memory=False,drop_last=False)
    valid_loader = DataLoader(valid_set, batch_size=8, shuffle=False, collate_fn=collate_fn, num_workers=8)

    model = AtomBind()
    
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), 1.2e-4, weight_decay=1e-6)   ### (model.parameters(), 1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=40, eta_min=1e-6)
    criterion = torch.nn.MSELoss()
    results=[]
    n_epoch = 200
    best_R = 0.0
    column=['epoch',
            'train_loss','valid_loss',
            'train_c_index','valid_c_index',
            'train_RMSE','valid_RMSE',
            'train_MAE','valid_MAE',
            'train_CORR','valid_CORR',
            'train_SD','valid_SD'] #列表头名称
    
    epoch=0
    file_name = time_string + ".csv"
    for epoch in range(n_epoch):
        ll,evaluation1  = train(model, train_loader, criterion, optimizer,epoch,device)
        if epoch%1==0:
            l,evaluation2 = valid(model, valid_loader, criterion,device)
           
            train_p=evaluation1['CORR']
            val_p=evaluation2['CORR']
          
            print(f'epoch {epoch+1} train_loss {ll:.5f} valid_loss {l:.5f} train_CORR {train_p:.5f} valid_CORR {val_p:.5f}')
            result=[epoch+1,
               round(ll, 5),round(l, 5),#loss
               round(evaluation1['c_index'], 5),round(evaluation2['c_index'], 5),#c_index
               round(evaluation1['RMSE'], 5),round(evaluation2['RMSE'], 5),#RMSE
               round(evaluation1['MAE'], 5),round(evaluation2['MAE'], 5),#MAE
               round(evaluation1['CORR'], 5),round(evaluation2['CORR'], 5),#CORR
               round(evaluation1['SD'], 5),round(evaluation2['SD'], 5)]#SD 
            results.append(result)

            file_dir = os.path.join('/root/hsy/AtomBind/train/plm-llm10/rs',file_name)


            rs=pd.DataFrame(columns=column,data=results)#将数据放进表格
            rs.to_csv(file_dir,mode='a' ) 
            clear_output()
            if evaluation2['CORR']>best_R:
                best_R= evaluation2['CORR']
                torch.save(model.state_dict(), '/root/hsy/AtomBind/train/plm-llm10/rs/model.pt')
            torch.save(model.state_dict(), '/root/hsy/AtomBind/train/plm-llm10/rs/model_finally.pt')
        scheduler.step()
        
    
    print("ok")
if __name__ == "__main__":
    main()