import itertools, json, math
import numpy as np
# Lane1B split seed0 60/40 random of 5x8x8x6x4
sizes=[5,8,8,6,4]; combos=np.array(list(itertools.product(*[range(k) for k in sizes])))
rng=np.random.default_rng(0); idx=rng.permutation(len(combos)); cut=int(0.6*len(combos))
tr,he=combos[idx[:cut]],combos[idx[cut:]]
def audit(tr,he,sizes,name):
    trs=set(map(tuple,tr)); hes=set(map(tuple,he))
    out={"task":name,"sizes":sizes,"total":len(tr)+len(he),"train":len(tr),"unseen":len(he),
      "entropy_bits":round(math.log2(len(tr)+len(he)),3),
      "combo_jaccard":len(trs&hes)/len(trs|hes),"combo_overlap":len(trs&hes)}
    # per-factor value coverage in train
    out["value_coverage"]=[f"{len(set(tr[:,j]))}/{sizes[j]}" for j in range(len(sizes))]
    # pair (2-factor marginal combo) coverage: fraction of unseen combos whose every pair appears in train; and mean pair coverage
    pair_seen={}
    for i,j in itertools.combinations(range(len(sizes)),2):
        pair_seen[(i,j)]=set(zip(tr[:,i],tr[:,j]))
    frac_allpairs=np.mean([all((c[i],c[j]) in pair_seen[(i,j)] for i,j in pair_seen) for c in he])
    out["unseen_all_pairs_seen_frac"]=float(frac_allpairs)
    out["pair_coverage"]={f"{i}-{j}":f"{len(s)}/{sizes[i]*sizes[j]}" for (i,j),s in pair_seen.items()}
    # triple coverage
    trip_seen={}
    for t in itertools.combinations(range(len(sizes)),3):
        trip_seen[t]=set(tuple(tr[:,list(t)][k]) for k in range(len(tr)))
    out["unseen_all_triples_seen_frac"]=float(np.mean([all(tuple(c[list(t)]) in trip_seen[t] for t in trip_seen) for c in he]))
    # nearest train combo Hamming distance for unseen (sample)
    dmin=[]
    for c in he[::max(1,len(he)//500)]:
        dmin.append(int((tr!=c).sum(1).min()))
    out["unseen_min_hamming_to_train_mean"]=float(np.mean(dmin))
    out["unseen_min_hamming_dist"]={str(k):int(v) for k,v in zip(*np.unique(dmin,return_counts=True))}
    # conditional entropy / mutual info between factors in train distribution (uniform over train combos)
    mi={}
    for i,j in itertools.combinations(range(len(sizes)),2):
        pij=np.zeros((sizes[i],sizes[j]))
        for a,b in zip(tr[:,i],tr[:,j]): pij[a,b]+=1
        pij/=pij.sum(); pi=pij.sum(1,keepdims=True); pj=pij.sum(0,keepdims=True)
        nz=pij>0; mi[f"{i}-{j}"]=round(float((pij[nz]*np.log2(pij[nz]/(pi@pj)[nz])).sum()),4)
    out["train_pairwise_MI_bits"]=mi
    return out
A=audit(tr,he,sizes,"lane1b 5x8x8x6x4 random60/40 seed0")
# Gemini 6x4x4 structured
sizes2=[6,4,4]; combos2=np.array(list(itertools.product(*[range(k) for k in sizes2])))
mask=np.array([(c[1]+c[2])%4==3 for c in combos2])
B=audit(combos2[~mask],combos2[mask],sizes2,"gemini 6x4x4 (a+b)%4==3")
# episodes per train combo
A["episodes_main"]=4000*192; A["episodes_per_train_combo"]=4000*192/len(tr)
A["episodes_population"]=16000*96
B["episodes_population"]=1800*64; B["episodes_per_train_combo"]=1800*64/int((~mask).sum())
B["episodes_per_pair"]=1800*64/12
print(json.dumps([A,B],indent=1))
import os
json.dump([A,B],open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"audit.json"),"w"),indent=1)
