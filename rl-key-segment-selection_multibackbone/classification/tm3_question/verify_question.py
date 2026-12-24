import torch, json, os
from pathlib import Path
from model import SegmentPointerPolicy
from key_segment_utils import question_segment_flags
from data import load_jsonl
from train_key_segment_selector_teacher_forcing import prompt_key,side_value
p=Path(os.environ['DATA_ROOT'])/'pairwise/prepared'
torch.manual_seed(42)
policy=SegmentPointerPolicy(16,hidden_dim=16,layers=1).eval()
for name in ['train','validation']:
 rows=list(map(json.loads,(p/(name+'_segments.jsonl')).open()))
 for start in range(0,len(rows),64):
  b=rows[start:start+64]
  v=torch.zeros(len(b),max(len(r['segments']) for r in b),dtype=torch.bool)
  m=torch.zeros_like(v)
  for j,r in enumerate(b):
   v[j,:len(r['segments'])]=True
   m[j,r['question_indices']]=True
  for greedy in [True,False]:
   out=policy.select(torch.randn(*m.shape,16),v,4,greedy,min_k=2,required_mask=m,require_one_from_mask=True)
   assert (out.selected_mask.sum(1)>=2).all() and (out.selected_mask.sum(1)<=4).all()
   assert (m.gather(1,out.indices)&out.selected_mask).any(1).all()
 print(name,len(rows),'greedy and sampled OK')
 pairs=load_jsonl(p/(name+'_pairs.jsonl'))
 keys=set()
 for pair in pairs:
  for side in 'ab':
   text=side_value(pair.metadata,'prompt',side)
   assert text and any(question_segment_flags(getattr(pair,'segments_'+side),text))
   keys.add(prompt_key(pair,side))
 assert len(keys)==len(rows)
 print(name,len(pairs),'pair masks OK')
