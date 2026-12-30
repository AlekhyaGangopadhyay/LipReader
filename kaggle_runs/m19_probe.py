import sys
sys.path.insert(0,'kaggle_runs')
from check_m18_reference import *
from collections import Counter
with torch.no_grad():
 h=[]
 for st in range(0,len(keys),32):
  x=torch.from_numpy(features[st:st+32,0].copy())
  z=base.head(base.rnn(base.project(x))[0])
  p=z.softmax(-1)
  t=p[:,:,list(SLOT_IDS[2])].sum(-1).max(1)
  h.extend(zip(t.indices.tolist(),t.values.tolist()))
 print(np.percentile(h,[0,5,10,25,50,75,90,95,100],axis=0))
 print('ties or weak',sum(p<=.1 for t,p in h))
