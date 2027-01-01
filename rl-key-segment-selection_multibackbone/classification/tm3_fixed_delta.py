"""Sweep fixed delta using frozen Floor0 full-prompt test candidates."""
import json, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import offline_vcache as v
sys.path.insert(0,str(v.PAPER))
import data, offline

ds='TM3/小样本'
src=v.ROOT/'TM3_离线vCache_完整Prompt_Floor0_容量all'/ds
out=v.ROOT/'TM3_固定8档Delta_完整Prompt_Floor0_容量all'
out.mkdir(exist_ok=True)
deltas=[.005,.01,.02,.06,.08,.1,.12,.15]
f=v.dataset(ds)
test=f[f.part=='test']
u=np.random.default_rng(data.SEED+51).random(len(f))[test.index]
ref=pd.concat([pd.read_parquet(v.REF/'taskmaster3/input'/f'{s}.parquet') for s in v.SPLITS],ignore_index=True)
assert np.array_equal(ref.state_id,f.state_id)
lo,hi=np.quantile(ref.cost[f.part=='train'],data.COST_QUANTILES)
cost=np.clip((ref.cost[test.index].to_numpy()-lo)/(hi-lo),0,1)
known={}
for line in (v.REF/'labels.jsonl').open():
    a,b,y=json.loads(line)
    known[a,b]=int(y)
jobs=[]
for p in sorted(src.glob('*/测试结果.json'),key=lambda p:('原版' not in p.parent.name,str(p))):
    r=json.loads(p.read_text())
    folder=p.parent
    assert 'VC_FLOOR 0.0 full prompt' in (folder/'评测.log').read_text()
    df=pd.read_csv(folder/'测试明细.csv',float_precision='round_trip')
    assert np.array_equal(df.state_id,test.state_id) and len(df)==1960 and r['budget']=='all'
    assert set(df.candidate.dropna())<=set(pd.read_csv(folder/'冻结缓存.csv').state_id)
    alpha=df.alpha.to_numpy()
    def mask(d):
        return np.isfinite(alpha)&df.candidate.notna().to_numpy()&(u>offline.vc_tau(np.nan_to_num(alpha),d))
    assert np.array_equal(mask(r['delta']),df.hit)
    assert np.isclose((cost[~df.hit.to_numpy()].sum()+r['wrong'])/cost.sum(),r['relative_loss'])
    for x in df[df.hit].itertuples():
        known[x.state_id,x.candidate]=int(x.correct)
    jobs.append((r,df,{d:mask(d) for d in deltas}))
assert len(jobs)==20
print('通过原始命中逐条核对及相对损失核对',len(jobs))
states={x.state_id:dict(prompt=x.prompt,response=x.answer) for x in f.itertuples()}
local=threading.local()
def judge(pair):
    if not hasattr(local,'judge'):
        from tm3_online import OnlineJudge
        local.judge=OnlineJudge(states,v.TM/'input/test.parquet','missing')
    return pair,int(local.judge.judge(*pair))
rows=[]
def save():
    table=pd.DataFrame(rows)
    table.to_csv(out/'固定Delta汇总.csv',index=False)
    lines=['# TM3 固定 δ 对比','','完整 Prompt，VC_FLOOR=0，容量 all。复用同一批模型快照和各自的冻结缓存，每组 1960 条。固定 δ 仅用于敏感性分析。',f'','已完成 %d / 160 组'%len(rows)]
    for d,g in table.groupby('delta'):
        lines+=['',f'## δ = {d:g}','','|模型|命中率|Precision|正确|错误|相对损失|','|---|---:|---:|---:|---:|---:|']
        for x in g.itertuples():
            prec='—' if pd.isna(x.precision_pct) else f'{x.precision_pct:.2f}%'
            lines.append(f'|{x.model}|{x.hit_pct:.3f}%|{prec}|{x.correct}|{x.wrong}|{x.relative_loss:.6f}|')
    tmp=out/'汇总.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(out/'固定Delta汇总.md')
with ThreadPoolExecutor(5) as pool:
    for r,df,masks in jobs:
        name=r['model']
        pairs=list(zip(df.state_id,df.candidate))
        detail=df[['state_id','candidate','alpha']].copy()
        for d,hit in masks.items():
            idx=np.flatnonzero(hit)
            missing=[pairs[i] for i in idx if pairs[i] not in known]
            if missing:
                print(name,d,'待查缓存或补判',len(missing))
                known.update(pool.map(judge,missing))
            y=np.full(len(df),np.nan)
            y[idx]=[known[pairs[i]] for i in idx]
            detail[f'hit_{d}']=hit
            detail[f'correct_{d}']=y
            h=len(idx)
            c=int(np.nansum(y))
            rows.append(dict(model=name,delta=d,vc_floor=0,budget='all',entries=r['entries'],queries=len(df),hits=h,correct=c,wrong=h-c,hit_pct=100*h/len(df),precision_pct=100*c/h if h else None,relative_loss=(cost[~hit].sum()+h-c)/cost.sum(),source=str(src/name)))
            save()
            print(len(rows),'/ 160',name,d,h,c)
        detail.to_csv(out/f'{name}_测试明细.csv',index=False)
