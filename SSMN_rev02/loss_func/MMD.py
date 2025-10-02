import torch
import torch.nn as nn
from my_utils import calcu_alpha
alpha = 0.2

def MMD(logits, y_q):
    log_p_y = torch.log_softmax(logits, dim=-1)  
    loss = -log_p_y.gather(dim=2, index=y_q).squeeze().view(-1).mean()  
    y_hat = log_p_y.max(dim=2)[1]  
    return loss, y_hat

def MILLO_loss_func(logits, protos, min_protos):
    d_fxq_protos = torch.sum(logits,dim = 1)
    protos_1 = protos.unsqueeze(dim=0)  
    protos_2 = protos.unsqueeze(dim=1)
    protos_squared_diff = (protos_1 - protos_2).pow(2).sum(dim=2)
    protos_squared_diff_1 = (protos_squared_diff.clamp(min=0) + 1e-8).sqrt()
    mask = torch.eye(protos_squared_diff_1.size(0), dtype=torch.bool, device=protos_squared_diff_1.device)
    protos_squared_diff_2 = protos_squared_diff_1.masked_fill(mask, float('inf'))
    min_protos_diff_new = torch.min(protos_squared_diff_2)
    alpha, min_protos = calcu_alpha.Alpha(min_protos_diff_new, min_protos)
    Loss_idl_m = d_fxq_protos - min_protos_diff_new.unsqueeze(dim=0) + alpha
    Loss_idl_m_2 = torch.relu(Loss_idl_m)
    return torch.sum(Loss_idl_m_2), min_protos