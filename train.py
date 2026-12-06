import time
from tqdm import tqdm
import yaml
import copy
import math
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchmetrics
from sklearn.metrics import roc_auc_score, mean_absolute_error, accuracy_score, r2_score
from model import FANG
from utils import count_parameters, init_params, seed_everything, get_split


def main_worker(args):
    seed_everything(args.seed)
    device = 'cuda:{}'.format(args.cuda)
    torch.cuda.set_device(args.cuda)

    e, u, x, y = torch.load('data/{}.pt'.format(args.dataset))
    e, u, x, y = e.cuda(), u.cuda(), x.cuda(), y.cuda()

    if len(y.size()) > 1:
        if y.size(1) > 1:
            y = torch.argmax(y, dim=1)
        else:
            y = y.view(-1)
    nclass = int(y.max().item()) + 1

    train, valid, test = get_split(args.dataset, y, nclass, args.seed) 
    train, valid, test = map(torch.LongTensor, (train, valid, test))
    train, valid, test = train.cuda(), valid.cuda(), test.cuda()

    nfeat = x.size(1)
    net = FANG(nclass, nfeat, args.nlayer, args.hidden_dim, args.num_heads, args.tran_dropout, args.feat_dropout, args.prop_dropout, args.norm).cuda()
    net.apply(init_params)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    print(count_parameters(net))

    res = []
    min_loss = 100.0
    max_acc = 0
    counter = 0
    evaluation = torchmetrics.Accuracy(task='multiclass', num_classes=nclass)

    for idx in range(args.epoch):

        net.train()
        optimizer.zero_grad()
        logits = net(e, u, x)

        loss = F.cross_entropy(logits[train], y[train]) 

        loss.backward()
        optimizer.step()

        net.eval()
        logits = net(e, u, x)

        val_loss = F.cross_entropy(logits[valid], y[valid]).item()

        val_acc = evaluation(logits[valid].cpu(), y[valid].cpu()).item()
        test_acc = evaluation(logits[test].cpu(), y[test].cpu()).item()
        res.append([val_loss, val_acc, test_acc])

        #print(idx, val_loss, val_acc, test_acc)

        if val_loss < min_loss:
            min_loss = val_loss
            counter = 0
        else:
            counter += 1

        if counter == 200:
            max_acc1 = sorted(res, key=lambda x: x[0], reverse=False)[0][-1]
            max_acc2 = sorted(res, key=lambda x: x[1], reverse=True)[0][-1]
            print(max_acc1, max_acc2)
            break
    max_acc1 = sorted(res, key=lambda x: x[0], reverse=False)[0][-1]
    max_acc2 = sorted(res, key=lambda x: x[1], reverse=True)[0][-1]
    
    return max_acc1,max_acc2


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--runs', type=int, default=10) 
    parser.add_argument('--cuda', type=int, default=5)
    parser.add_argument('--epoch', type=int, default=2000)
    parser.add_argument('--nlayer', type=int, default=2) 
    parser.add_argument('--num_heads', type=int, default=2)
    parser.add_argument('--hidden_dim', type=int, default=16) 
    parser.add_argument('--lr', type=float, default=0.0002)
    parser.add_argument('--weight_decay', type=float, default=0.001) 
    parser.add_argument('--tran_dropout', type=float, default=0.2)
    parser.add_argument('--feat_dropout', type=float, default=0.2)
    parser.add_argument('--prop_dropout', type=float, default=0.2)
    parser.add_argument('--num_centers', type=int, default=12)
    parser.add_argument('--dataset', default='wikics')
    parser.add_argument('--image', type=int, default=0)
    parser.add_argument('--norm', default='none')

    args = parser.parse_args()

    def set_seed(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)


    results=[]
    time_results=[]
    SEEDS = np.arange(1, 11)
    for RP in tqdm(range(args.runs)):
        args.seed = SEEDS[RP]
        set_seed(args.seed)
        best_val_acc, best_test_acc = main_worker(args)
        results.append(best_test_acc)

    run_sum=0
    epochsss=0
    for i in time_results:
        run_sum+=sum(i)
        epochsss+=len(i)


    mean_acc = np.mean(results)*100
    std_acc = np.std(results, ddof=1)*100
    print(f"{mean_acc:.2f} ± {std_acc:.2f}")
    # main_worker(args, config)

