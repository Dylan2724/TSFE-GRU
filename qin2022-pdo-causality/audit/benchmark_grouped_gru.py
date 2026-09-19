"""Compute-only benchmark; does not produce experiment results."""
import time
import torch
import numpy as np

def benchmark(groups):
    hidden=10
    gru=torch.nn.GRU(groups,hidden*groups,batch_first=True).cuda()
    mask_h=torch.zeros_like(gru.weight_hh_l0)
    mask_i=torch.zeros_like(gru.weight_ih_l0)
    for gate in range(3):
        for group in range(groups):
            rows=slice(gate*groups*hidden+group*hidden,gate*groups*hidden+(group+1)*hidden)
            mask_h[rows,group*hidden:(group+1)*hidden]=1
            mask_i[rows,group]=1
    with torch.no_grad():
        gru.weight_hh_l0.mul_(mask_h);gru.weight_ih_l0.mul_(mask_i)
    weights=torch.nn.Parameter(torch.randn(groups,hidden,device='cuda')*.1)
    bias=torch.nn.Parameter(torch.zeros(groups,device='cuda'))
    optimizer=torch.optim.RMSprop(list(gru.parameters())+[weights,bias],lr=.001,momentum=.9)
    x=torch.randn(32,60,groups,device='cuda');y=torch.randn(32,groups,device='cuda')
    torch.cuda.synchronize();start=time.time()
    for _ in range(30):
        optimizer.zero_grad()
        _,h=gru(x)
        p=(h[0].reshape(32,groups,hidden)*weights).sum(-1)+bias
        loss=(p-y).abs().mean(0).sum();loss.backward()
        gru.weight_hh_l0.grad.mul_(mask_h);gru.weight_ih_l0.grad.mul_(mask_i)
        optimizer.step()
    torch.cuda.synchronize()
    elapsed=time.time()-start
    print(groups,'models;',elapsed,'seconds per 30 steps;',elapsed/30*4500,'estimated seconds per 100 epochs',flush=True)

for groups in [30,210]:
    benchmark(groups)
