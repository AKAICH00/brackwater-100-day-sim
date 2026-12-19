import json, statistics, sys
from model import run, RULES
rows=[]
for seed in range(1000,1050) if '--all' in sys.argv else [1020]:
    row=[]
    for rule in RULES:
        frames=[] if '--frames' in sys.argv and seed==1020 else None
        v=run(seed,rule,frames=frames)
        if frames is not None:
            with open(rule+'.json','w') as out:
                json.dump(frames,out)
        row.append(v['final'])
        if seed==1020:
            print(rule,v['final'],v['sha256'],[x['name'] for x in v['cast'] if x['alive']])
    rows.append(row)
if len(rows)>1:
    print('Medians',list(map(statistics.median,zip(*rows))))
    print('Wins',sum(b>a for a,b,*_ in rows))
