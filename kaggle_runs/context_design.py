"""Predetermine balanced GRID speaker prompts using only eligible support identifiers."""
from collections import Counter, defaultdict, deque
from itertools import combinations
import random


def demand(ok,message):
    if not ok:raise ValueError(message)


def pair_code(code):
    demand(len(code)==6,"Need six-character GRID identifiers")
    return code[2:4]


def verify_draw(clips):
    demand(len(set(clips))==len(clips)==100,"Need 100 distinct prompts per draw")
    demand(Counter(k[2] for k in clips)==Counter({a:25 for a in "abiw"}),"Preposition imbalance")
    demand(Counter(k[3] for k in clips)==Counter({v:4 for v in "abcdefghijklmnopqrstuvxyz"}),"Letter imbalance")


def assign(keys,lower,upper,prices):
    """Integral minimum cost flow for four preposition and 25 letter quotas."""
    graph=defaultdict(list)
    def edge(a,b,capacity,cost):
        demand(capacity>=0,"Negative residual capacity")
        ab=[b,capacity,cost,len(graph[b])]
        ba=[a,0,-cost,len(graph[a])]
        graph[a].append(ab)
        graph[b].append(ba)
        return ab
    source,target="start","end"
    for p in "abiw":
        edge(source,"p"+p,25-sum(lower[k] for k in keys if k[0]==p),0)
    for l in "abcdefghijklmnopqrstuvxyz":
        edge("l"+l,target,4-sum(lower[k] for k in keys if k[1]==l),0)
    arcs=defaultdict(list)
    for k in keys:
        for j in range(lower[k],upper[k]):
            arcs[k].append(edge("p"+k[0],"l"+k[1],1,prices[k][j]))
    for _ in range(100-sum(lower.values())):
        prev={}
        dist={source:0}
        queue=deque([source])
        while queue:
            a=queue.popleft()
            for ab in graph[a]:
                b,cap,cost,_=ab
                if cap and dist[a]+cost<dist.get(b,float("inf")):
                    prev[b]=(a,ab)
                    dist[b]=dist[a]+cost
                    if b not in queue:queue.append(b)
        demand(target in prev,"No feasible enrollment draw")
        node=target
        while node!=source:
            parent,ab=prev[node]
            ab[1]-=1
            graph[node][ab[3]][1]+=1
            node=parent
    return {k:lower[k]+sum(arc[1]==0 for arc in arcs[k]) for k in keys}


def make_design(original,speaker,mode,seed=42):
    """Five draws. No query labels, visual features or prediction scores are inputs."""
    demand(len(original)==5 and mode in {"redistribute","cover"},"Unknown design")
    for clips in original:verify_draw(clips)
    remaining=Counter(v for clips in original for v in clips)
    initial=remaining.copy()
    used=Counter()
    groups=defaultdict(list)
    for k in sorted(remaining):groups[pair_code(k)].append(k)
    keys=sorted(groups)
    draws=[]
    for d in range(5):
        rng=random.Random(f"m17:{seed}:{speaker}:{mode}:{d}")
        n=5-d
        lower,upper,prices,options={},{},{},{}
        for k in keys:
            v=groups[k].copy()
            rng.shuffle(v)
            if mode=="redistribute":
                # Assign each pair either floor or ceil of its remaining mean.
                v.sort(key=lambda clip:-remaining[clip])
                total=sum(remaining[j] for j in v)
                lower[k]=total//n
                upper[k]=(total+n-1)//n
                prices[k]=[rng.randrange(100) for _ in range(upper[k])]
            else:
                v.sort(key=lambda clip:used[clip])
                lower[k]=0
                upper[k]=min(len(v),4)
                # A second copy of a pair costs more than all possible reuse penalties.
                prices[k]=[1000000*int(i>0)+100*used[v[i]]+rng.randrange(20) for i in range(upper[k])]
            options[k]=v
        counts=assign(keys,lower,upper,prices)
        chosen=[v for k in keys for v in options[k][:counts[k]]]
        verify_draw(chosen)
        used.update(chosen)
        if mode=="redistribute":
            remaining.subtract(chosen)
            demand(min(remaining.values())>=0 and max(remaining.values())<n,"Bad remaining clip counts")
        draws.append(sorted(chosen))
    demand(set(used)<=set(initial),"Ineligible speaker clips")
    if mode=="redistribute":
        demand(initial==used,"Exposure mismatch")
        total=Counter(pair_code(k) for clips in original for k in clips)
        demand(sum(len(set(map(pair_code,x))) for x in draws)==sum(min(5,c) for c in total.values()),
               "Pair balance did not reach its exposure bound")
    return draws


def summarize(draws):
    counts=[Counter(map(pair_code,g)) for g in draws]
    return dict(coverage=sum(len(c) for c in counts)/len(counts),
                at_in_coverage=sum(sum(k[0] in "ai" for k in c) for c in counts)/len(counts),
                unique_clips=len({k for row in draws for k in row}),
                shared=sum(len(set(a)&set(b)) for a,b in combinations(draws,2))/10)
