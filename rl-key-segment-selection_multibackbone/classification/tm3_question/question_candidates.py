import re
from functools import lru_cache

@lru_cache(maxsize=8192)
def question(prompt):
    return re.split(r'\[当前问题\]\s*[:：]\s*',prompt)[-1].strip()

@lru_cache(maxsize=16384)
def mask(parts,prompt):
    text=question(prompt)
    return tuple(bool(re.search(r'\w',t) and re.search(r'(?<!\w)'+re.escape(t.strip())+r'(?!\w)',text,re.I)) for t in parts)

def flags(segments,prompt):
    return list(mask(tuple(segments),prompt))

def prepare():
    import json,os
    from pathlib import Path
    src=Path(os.environ['ORIG_TM3'])/'pairwise/prepared'
    dst=Path(os.environ['DATA_ROOT'])/'pairwise/prepared'
    for split,total in [('train',2844),('validation',398)]:
        table={}
        fallback=0
        def file(kind):return split+'_'+kind+'.jsonl'
        with (dst/file('segments')).open('w') as out:
            for r in map(json.loads,(src/file('segments')).open()):
                p=r['prompt']
                s=r['segments']
                assert '[当前问题]' in p
                if not any(flags(s,p)):
                    fallback+=1
                    for v in re.findall(r"\w+(?:['’\-]\w+)*",question(p)):
                        if v.casefold() not in {x.casefold() for x in s}:
                            s.append(v)
                r['question_indices']=[i for i,b in enumerate(flags(s,p)) if b]
                assert r['question_indices'] and len(set(t.casefold() for t in s))>=2
                table[r['pair_index']]=s
                print(json.dumps(r,ensure_ascii=False),file=out)
        assert len(table)==total
        with (dst/file('pairs')).open('w') as out:
            for r in map(json.loads,(src/file('pairs')).open()):
                for side in 'ab':
                    parts=table[r['pair_index_'+side]]
                    assert any(flags(parts,r['prompt_'+side]))
                    r['segments_'+side]=parts
                print(json.dumps(r,ensure_ascii=False),file=out)
        print(split,total,'fallback',fallback,'max segments',max(map(len,table.values())))
if __name__=='__main__':prepare()
