"""Block-diagonal packing of independent GRUs; no shared parameters or losses.

This file supports the user's existing Python 3.7 / torch 1.10 CUDA environment.
Analysis/initialization use the main environment. No optimizer state crosses groups.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import json
import time
from pathlib import Path
import numpy as np
import torch

class IndependentGRUs(torch.nn.Module):
    def __init__(self, initial):
        super().__init__()
        self.groups=initial['output.weight'].shape[0]
        self.hidden=initial['output.weight'].shape[-1]
        g,h=self.groups,self.hidden
        self.gru=torch.nn.GRU(g,g*h,batch_first=True)
        self.head=torch.nn.Parameter(torch.tensor(initial['output.weight'][:,0,:]))
        self.bias=torch.nn.Parameter(torch.tensor(initial['output.bias'][:,0]))
        self.register_buffer('mask_i',torch.zeros(3*g*h,g))
        self.register_buffer('mask_h',torch.zeros(3*g*h,g*h))
        with torch.no_grad():
            self.gru.weight_ih_l0.zero_();self.gru.weight_hh_l0.zero_()
            for gate in range(3):
                for group in range(g):
                    row=slice(gate*g*h+group*h,gate*g*h+(group+1)*h)
                    source=slice(gate*h,(gate+1)*h)
                    columns=slice(group*h,(group+1)*h)
                    self.gru.weight_ih_l0[row,group]=torch.tensor(initial['gru.weight_ih_l0'][group,source,0])
                    self.gru.weight_hh_l0[row,columns]=torch.tensor(initial['gru.weight_hh_l0'][group,source,:])
                    self.gru.bias_ih_l0[row]=torch.tensor(initial['gru.bias_ih_l0'][group,source])
                    self.gru.bias_hh_l0[row]=torch.tensor(initial['gru.bias_hh_l0'][group,source])
                    self.mask_i[row,group]=1;self.mask_h[row,columns]=1

    def forward(self,x):
        _,hidden=self.gru(x)
        hidden=hidden[0].reshape(x.shape[0],self.groups,self.hidden)
        return (hidden*self.head).sum(-1)+self.bias

    def mask_gradients(self):
        self.gru.weight_ih_l0.grad.mul_(self.mask_i)
        self.gru.weight_hh_l0.grad.mul_(self.mask_h)

    def unpack(self):
        g,h=self.groups,self.hidden
        output={k:[] for k in ['gru.weight_ih_l0','gru.weight_hh_l0','gru.bias_ih_l0','gru.bias_hh_l0','output.weight','output.bias']}
        for group in range(g):
            rows=torch.cat([torch.arange(gate*g*h+group*h,gate*g*h+(group+1)*h) for gate in range(3)]).to(self.head.device)
            output['gru.weight_ih_l0'].append(self.gru.weight_ih_l0[rows,group,None].detach().cpu().numpy())
            output['gru.weight_hh_l0'].append(self.gru.weight_hh_l0[rows,group*h:(group+1)*h].detach().cpu().numpy())
            output['gru.bias_ih_l0'].append(self.gru.bias_ih_l0[rows].detach().cpu().numpy())
            output['gru.bias_hh_l0'].append(self.gru.bias_hh_l0[rows].detach().cpu().numpy())
            output['output.weight'].append(self.head[group,None].detach().cpu().numpy())
            output['output.bias'].append(self.bias[group,None].detach().cpu().numpy())
        return {k:np.stack(v) for k,v in output.items()}

def configure():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available()

def validate(directory):
    configure()
    torch.manual_seed(102)
    class Single(torch.nn.Module):
        def __init__(self):
            super().__init__();self.gru=torch.nn.GRU(1,10,batch_first=True);self.output=torch.nn.Linear(10,1)
        def forward(self,x):
            return self.output(self.gru(x)[1][0])
    singles=[Single().cuda() for _ in range(3)]
    initial={k:np.stack([m.state_dict()[k].cpu().numpy() for m in singles]) for k in singles[0].state_dict()}
    grouped=IndependentGRUs(initial).cuda()
    opts=[torch.optim.RMSprop(m.parameters(),lr=.001,momentum=.9) for m in singles]
    grouped_opt=torch.optim.RMSprop(grouped.parameters(),lr=.001,momentum=.9)
    forward_errors=[];weight_errors=[]
    for step in range(10):
        x=torch.randn(32,60,3,device='cuda');y=torch.randn(32,3,device='cuda')
        references=[]
        for j,(m,opt) in enumerate(zip(singles,opts)):
            opt.zero_grad();p=m(x[:,:,j,None]);references.append(p[:,0].detach())
            (p[:,0]-y[:,j]).abs().mean().backward();opt.step()
        grouped_opt.zero_grad();prediction=grouped(x)
        forward_errors.append(float((prediction-torch.stack(references,1)).abs().max()))
        # Sum of per-network mean losses is essential: no 1/groups shrinkage.
        (prediction-y).abs().mean(0).sum().backward();grouped.mask_gradients();grouped_opt.step()
        unpacked=grouped.unpack()
        errors=[np.max(abs(unpacked[k][j]-m.state_dict()[k].cpu().numpy()))
                for j,m in enumerate(singles) for k in unpacked]
        weight_errors.append(float(max(errors)))
    result=dict(torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(0),
        maximum_forward_error=max(forward_errors),maximum_parameter_error=max(weight_errors),steps=10,
        tf32=False,deterministic=True)
    assert result['maximum_forward_error']<2e-5,result
    assert result['maximum_parameter_error']<2e-5,result
    Path(directory).mkdir(parents=True,exist_ok=True)
    (Path(directory)/'grouped_equivalence.json').write_text(json.dumps(result,indent=2))
    print('EQUIVALENCE PASSED',json.dumps(result),flush=True)

def train(package):
    configure()
    package=Path(package)
    meta=json.loads((package/'package.json').read_text())
    initial=dict(np.load(package/'initial.npz'))
    net=IndependentGRUs(initial).cuda()
    data=np.load(package/'training_data.npz')
    series=torch.tensor(data['series'],device='cuda')  # [raw time, model group]
    targets=torch.tensor(data['targets'],dtype=torch.long,device='cuda')
    permutations=np.load(package/'permutations.npy')  # epoch x sample x group
    group=torch.arange(net.groups,device='cuda')[None,:]
    lag=torch.arange(-60,0,device='cuda')[None,:,None]
    optimizer=torch.optim.RMSprop(net.parameters(),lr=.001,momentum=.9)
    logs=[];start=time.time();net.train()
    for epoch,permutation in enumerate(permutations):
        order=torch.tensor(permutation,dtype=torch.long,device='cuda')
        total=torch.zeros(net.groups,device='cuda')
        for batch in order.split(32):
            t=targets[batch]
            x=series[t[:,None,:]+lag,group[:,None,:]]
            y=series[t,group]
            optimizer.zero_grad(set_to_none=True)
            losses=(net(x)-y).abs().mean(0)
            losses.sum().backward();net.mask_gradients();optimizer.step()
            total+=losses.detach()*len(batch)
        logs.append((total/len(order)).cpu().numpy())
        if (epoch+1)%10==0:
            print('epoch',epoch+1,'of',len(permutations),'elapsed_seconds',round(time.time()-start,1),flush=True)
    np.savez_compressed(package/'trained.npz',**net.unpack())
    np.save(package/'losses.npy',np.stack(logs))
    metadata=dict(torch=torch.__version__,python=__import__('sys').version,cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),device=torch.cuda.get_device_name(0),groups=net.groups,
        seconds=time.time()-start,tf32=False,deterministic=True,epochs=len(permutations),
        optimizer='RMSprop lr=.001 momentum=.9; sum of independent mean L1 losses',
        architecture='Block-diagonal packing of independent 1-layer 10-unit GRUs; masked cross-group gradients')
    (package/'cuda_environment.json').write_text(json.dumps(metadata,indent=2))
    print('TRAINING COMPLETE',json.dumps(metadata),flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--validate',type=Path);parser.add_argument('--package',type=Path)
    args=parser.parse_args()
    if args.validate:
        validate(args.validate)
    if args.package:
        train(args.package)
