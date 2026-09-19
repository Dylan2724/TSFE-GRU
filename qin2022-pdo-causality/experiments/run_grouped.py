"""Prepare/reconstruct the mathematically independent batched CUDA experiment.

CPU reference runners remain available. The CUDA core is deliberately standalone
so an existing older CUDA-enabled environment can be used without modifying it.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
import run_30_seeds as base
import run_literal_si as literal
from src.model_sgru import GRUPath,recursive_forecast

def prepare(output,family,epochs=100,seeds=30):
    output=Path(output)
    if (output/'compute'/'trained.npz').exists():
        raise RuntimeError('A trained package already exists; use finish or a new directory.')
    window,seasonal=(13,12) if family=='literal' else ((6,6) if family=='window6' else (6,12))
    config=dict(end='2020-12',epochs=epochs,seeds=seeds,window=window,seasonal_period=seasonal,
        momentum=.9,lag=60,horizon=6,split='1979-01',batch_size=32,hidden=10,lr=.001,
        family=family,engine='independent block-diagonal CUDA GRUs',
        scaler='training-only minmax [-1,1]',rolling='expanding preprocessing; frozen causal network weights',
        data_sha256=base.sha256(base.ROOT/'data'/'pdo_monthly.csv'))
    files=sorted((base.ROOT/'src').glob('*.py'))+[Path(__file__),Path(base.__file__),Path(literal.__file__),Path(__file__).with_name('grouped_cuda_core.py')]
    config['training_code_sha256']=hashlib.sha256(b''.join(p.name.encode()+p.read_bytes()
        for p in files if p.name not in ['evaluate.py','leakage_diagnostic.py'])).hexdigest()
    output.mkdir(parents=True,exist_ok=True)
    package=output/'compute';package.mkdir(exist_ok=True)
    (output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    p=literal.prepare(config) if family=='literal' else base.prepare(config)
    dates,y,a,b,targets,origins,histories,rolling,rlo,rspan,truth,pattern=p
    series_list=[];states=[];orders=[];groups=[]
    keys=['centered_T','centered_S','centered_R','causal_T','causal_S','causal_R','GRU']
    for seed in range(seeds):
        for number,key in enumerate(keys):
            component=number%3
            raw=y[:1500] if key=='GRU' else (a if number<3 else b)[:1500,component]
            low,high=np.nanmin(raw),np.nanmax(raw);span=max(high-low,1e-12)
            series_list.append(((raw-low)*2/span-1).astype(np.float32))
            model_seed=seed*10+(component if key!='GRU' else 0)
            torch.manual_seed(model_seed)
            net=GRUPath()
            states.append({k:v.detach().numpy() for k,v in net.state_dict().items()})
            generator=torch.Generator().manual_seed(model_seed+100000)
            orders.append(np.stack([torch.randperm(len(targets),generator=generator).numpy().astype(np.int32)
                                    for _ in range(epochs)]))
            groups.append(dict(seed=seed,key=key,model_seed=model_seed,low=float(low),span=float(span)))
    np.savez_compressed(package/'initial.npz',**{k:np.stack([s[k] for s in states]) for k in states[0]})
    np.savez_compressed(package/'training_data.npz',series=np.stack(series_list,axis=1),targets=targets)
    np.save(package/'permutations.npy',np.stack(orders,axis=-1))
    (package/'package.json').write_text(json.dumps(dict(config=config,groups=groups),indent=2),encoding='utf-8')
    (package/'preparation_environment.json').write_text(json.dumps(dict(python=sys.version,torch=torch.__version__,numpy=np.__version__),indent=2))
    print('Prepared',family,len(groups),'independent networks;',len(targets),'training targets;',len(origins),'origins',flush=True)

def finish(output):
    torch.set_num_threads(1)
    output=Path(output);package=output/'compute'
    meta=json.loads((package/'package.json').read_text());config=meta['config']
    weights=np.load(package/'trained.npz');losses=np.load(package/'losses.npy')
    assert losses.shape==(config['epochs'],len(meta['groups'])) and np.isfinite(losses).all()
    p=literal.prepare(config) if config['family']=='literal' else base.prepare(config)
    dates,y,a,b,targets,origins,histories,rolling,rlo,rspan,truth,pattern=p
    for name in ['predictions','checkpoints','training']:
        (output/name).mkdir(exist_ok=True)
    raw_history=np.stack([y[t-59:t+1] for t in origins])
    baseline={'Persistence':base.persistence(y,origins),'AR':base.predict_ar(base.fit_ar(y[:1500]),raw_history)}
    for name,comp in [('centered',a),('causal',b)]:
        paths=[]
        for j in range(3):
            valid=comp[:1500,j];valid=valid[np.isfinite(valid)]
            paths.append(base.predict_ar(base.fit_ar(valid,max_order=12),histories[name][:,:,j]))
        baseline['SAR-'+name]=np.sum(paths,axis=0)
    for seed in range(config['seeds']):
        predictions=dict(baseline);checkpoint={};logs={};paths={'centered':[],'causal':[],'rolling':[]}
        for i,group in enumerate(meta['groups']):
            if group['seed']!=seed:
                continue
            key=group['key'];low=group['low'];span=group['span']
            state={k:torch.tensor(weights[k][i]) for k in weights.files}
            net=GRUPath();net.load_state_dict(state)
            checkpoint[key]=state;logs[key]=dict(low=low,span=span,losses=losses[:,i].tolist())
            if key=='GRU':
                predictions['GRU']=(recursive_forecast(net,(raw_history-low)*2/span-1)+1)*span/2+low
            else:
                name,component=key.split('_');j=['T','S','R'].index(component)
                pred=recursive_forecast(net,(histories[name][:,:,j]-low)*2/span-1)
                paths[name].append((pred+1)*span/2+low)
                if name=='causal':
                    x=(rolling[:,:,j]-rlo[:,j,None])*2/rspan[:,j,None]-1
                    rp=recursive_forecast(net,x)
                    paths['rolling'].append((rp+1)*rspan[:,j,None]/2+rlo[:,j,None])
        for name in ['centered','causal','rolling']:
            predictions['SGRU-'+name]=np.sum(paths[name],axis=0)
            if name!='rolling':
                predictions['components-'+name]=np.stack(paths[name],axis=-1)
        np.savez_compressed(output/'predictions'/f'seed_{seed:02d}.npz',truth=truth,origins=origins,
            origin_dates=dates[origins].strftime('%Y-%m').to_numpy(dtype=str),**predictions)
        torch.save(checkpoint,output/'checkpoints'/f'seed_{seed:02d}.pt')
        (output/'training'/f'seed_{seed:02d}.json').write_text(json.dumps(logs),encoding='utf-8')
        print('Reconstructed seed',seed,flush=True)
    environment=json.loads((package/'cuda_environment.json').read_text())
    environment['initialization_and_inference']=json.loads((package/'preparation_environment.json').read_text())
    environment['seeds']=list(range(config['seeds']))
    (output/'environment.json').write_text(json.dumps(environment,indent=2),encoding='utf-8')
    print('All predictions reconstructed',output,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','finish'])
    parser.add_argument('--family',choices=['literal','window6','season12'],default='literal')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=100)
    parser.add_argument('--seeds',type=int,default=30)
    args=parser.parse_args()
    if args.action=='prepare':
        prepare(args.output,args.family,args.epochs,args.seeds)
    else:
        finish(args.output)
