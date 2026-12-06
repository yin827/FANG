import math
import time
from scipy.special import comb
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.nn.init import xavier_uniform_, xavier_normal_, constant_

class DirectLinearEigenAttention(nn.Module):
    def __init__(self, in_channels, out_channels, num_heads,dropout):
        super().__init__()
        self.num_heads = num_heads
        self.out_channels = out_channels
        self.scale = out_channels ** -0.5
        self.Wq = nn.Linear(in_channels, out_channels * num_heads)
        self.Wk = nn.Linear(in_channels, out_channels * num_heads)
        self.Wv = nn.Linear(in_channels, out_channels * num_heads)
        self.Wo = nn.Linear(out_channels * num_heads, in_channels)
        self.v_dropout = nn.Dropout(dropout)

    def feature_map(self, x):
        return F.elu(x) + 1.0

    def forward(self, x):
        N = x.size(0)
        
        q = self.Wq(x).view(N, self.num_heads, self.out_channels) * self.scale
        k = self.Wk(x).view(N, self.num_heads, self.out_channels) * self.scale
        v = self.Wv(x).view(N, self.num_heads, self.out_channels)
        v = self.v_dropout(v)
        
        phi_q = self.feature_map(q) # [N, H, D]
        phi_k = self.feature_map(k) # [N, H, D]
        k_v = torch.einsum("nhd,nhm->hdm", phi_k, v) 
        num = torch.einsum("nhd,hdm->nhm", phi_q, k_v) # [N, H, M]
        k_sum = phi_k.sum(dim=0) # [H, D]
        den = torch.einsum("nhd,hd->nh", phi_q, k_sum) # [N, H]
        out = num / (den.unsqueeze(-1) + 1e-6) # [N, H, M]
        
        out = out.reshape(N, self.num_heads * self.out_channels)
        return self.Wo(out),None

class SineEncoding(nn.Module):
    def __init__(self, hidden_dim=128, e_min=0.0, e_max=2.0, overlap_factor=0.693):
        super(SineEncoding, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_C = hidden_dim - 1
        self.centers = nn.Parameter(torch.linspace(e_min, e_max, self.num_C))
        d = (e_max - e_min) / (self.num_C - 1)
        
        gamma_init_value = overlap_factor / (d ** 2)
        self.gamma = nn.Parameter(torch.ones(self.num_C) * gamma_init_value)

    def forward(self, e):
        e_expand = e.unsqueeze(1)     
        c_expand = self.centers.unsqueeze(0) 
        g_expand = self.gamma.unsqueeze(0)   
        
        rbf_features = torch.exp(-g_expand * torch.pow(e_expand - c_expand, 2))
        combined_features = torch.cat((e_expand, rbf_features), dim=1)
        return combined_features

    
class FeedForwardNetwork(nn.Module):

    def __init__(self, input_dim, hidden_dim, output_dim):
        super(FeedForwardNetwork, self).__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.gelu = nn.GELU()
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.layer1(x)
        x = self.gelu(x)
        x = self.layer2(x)
        return x



class FangLayer(nn.Module):
    def __init__(self, nbases, ncombines, prop_dropout=0.0, norm='none', temp=None):
        super(FangLayer, self).__init__()
        self.prop_dropout = nn.Dropout(prop_dropout)
        
        self.m = nbases      
        self.d = ncombines 
        self.dim = self.d
        self.temp = temp if temp is not None else self.m
        self.W_Q = nn.Parameter(torch.Tensor(self.m, self.d, self.dim))
        self.W_K = nn.Parameter(torch.Tensor(self.m, self.d, self.dim))
        self.W_mix = nn.Parameter(torch.Tensor(self.m, self.m))

        self.norm_type = norm
        if norm == 'layer':
            self.norm = nn.LayerNorm(self.d)
        elif norm == 'batch':
            self.norm = nn.BatchNorm1d(self.d)
        else:
            self.norm = None 

        self.reset_parameters()

    def reset_parameters(self):
        std_Q = 1. / math.sqrt(self.dim)
        self.W_Q.data.uniform_(-std_Q, std_Q)
        
        std_K = 1. / math.sqrt(self.dim)
        self.W_K.data.uniform_(-std_K, std_K)
        
        std_mix = 1. / math.sqrt(self.m)
        self.W_mix.data.uniform_(-std_mix, std_mix)

    def forward(self, x):
        N = x.size(0)
        x_dropped = self.prop_dropout(x)
        Q = torch.einsum('nmd,mdh->nmh', x_dropped, self.W_Q)       
        K_local = torch.einsum('nmd,mdh->nmh', x_dropped, self.W_K) 
        K_global = K_local.mean(dim=0) 

        score = torch.einsum('nmh,mh->nm', Q, K_global)
        score = torch.sigmoid(score)

        score_mixed = torch.mm(score, self.W_mix)
        att = torch.softmax(score_mixed / self.temp, dim=1) 
        att = att.unsqueeze(-1) 
        
        out = (att * x_dropped).sum(dim=1)
        if self.norm is not None:
            out = self.norm(out)
            out = F.relu(out)

        return out


class FANG(nn.Module):

    def __init__(self, nclass, nfeat, nlayer=1, hidden_dim=128, nheads=1,
                tran_dropout=0.0, feat_dropout=0.0, prop_dropout=0.0, norm='none'):
        super(FANG, self).__init__()

        self.norm = norm
        self.nfeat = nfeat
        self.nlayer = nlayer
        self.nheads = nheads
        self.hidden_dim = hidden_dim
        
        self.feat_encoder = nn.Sequential(
            nn.Linear(nfeat, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, nclass),
        )

        self.linear_encoder = nn.Linear(nfeat, hidden_dim)
        self.classify = nn.Linear(hidden_dim, nclass)

        self.eig_encoder = SineEncoding(hidden_dim)
        self.decoder = nn.Linear(hidden_dim, nheads)

        self.mha_norm = nn.LayerNorm(hidden_dim)
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.mha_dropout = nn.Dropout(tran_dropout)
        self.ffn_dropout = nn.Dropout(tran_dropout)
        self.linear_attn = DirectLinearEigenAttention(
            in_channels=hidden_dim, 
            out_channels=hidden_dim // nheads, 
            num_heads=nheads,
            dropout=tran_dropout
        )
        self.ffn = FeedForwardNetwork(hidden_dim, hidden_dim, hidden_dim)

        self.feat_dp1 = nn.Dropout(feat_dropout)
        self.feat_dp2 = nn.Dropout(feat_dropout)
        if norm == 'none':
            self.layers = nn.ModuleList([FangLayer(nheads+1, nclass, prop_dropout, norm=norm) for i in range(nlayer)])
        else:
            self.layers = nn.ModuleList([FangLayer(nheads+1, hidden_dim, prop_dropout, norm=norm) for i in range(nlayer)])
        

    def forward(self, e, u, x):
        N = e.size(0)
        ut = u.permute(1, 0)

        if self.norm == 'none':
            h = self.feat_dp1(x)
            h = self.feat_encoder(h)
            h = self.feat_dp2(h)
        else:
            h = self.feat_dp1(x)
            h = self.linear_encoder(h)

        eig = self.eig_encoder(e)   # [N, d]

        mha_eig = self.mha_norm(eig)
        mha_eig, attn = self.linear_attn(mha_eig)
        eig = eig + self.mha_dropout(mha_eig)

        ffn_eig = self.ffn_norm(eig)
        ffn_eig = self.ffn(ffn_eig)
        eig = eig + self.ffn_dropout(ffn_eig)

        new_e = self.decoder(eig)   # [N, m]

        for conv in self.layers:
            basic_feats = [h]
            utx = ut @ h
            for i in range(self.nheads):
                basic_feats.append(u @ (new_e[:, i].unsqueeze(1) * utx))  # [N, d]
            basic_feats = torch.stack(basic_feats, axis=1)                # [N, m, d]
            h = conv(basic_feats)

        if self.norm == 'none':
            return h
        else:
            h = self.feat_dp2(h)
            h = self.classify(h)
            return h

