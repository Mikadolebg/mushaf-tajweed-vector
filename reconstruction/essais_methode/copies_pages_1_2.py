import sys;sys.path[:0]=['.','outils','sortie/essais']
import numpy as np
from dedouble import doublons,S
from comptes import lineaire
np.set_printoptions(linewidth=220)
def regle(d,n):
    best=(-1,)
    for per in np.arange(6.884,6.8905,2e-5):
        u=(d+1)/per                      # après d+1 lignes, on a perdu ~u lignes : le doublon k tombe où (d+1)/per+c franchit un entier
        for c in np.arange(0,1,.01):
            v=np.floor((d+1)/per+c)!=np.floor(d/per+c)
            if v.sum()>best[0]:best=(int(v.sum()),per,c)
    return best
R={}
for n in (1,2):
    a=np.load(S+f'brute{n}.npy');idx=[]
    for nom,b in (('rang',a),('col',a.transpose(1,0,2))):
        d=doublons(b);f,per,c=regle(d,len(b));x=np.arange(len(b)-1);e=x[np.floor((x+1)/per+c)!=np.floor(x/per+c)]
        print(n,nom,f,'/',len(d),per,c,'hors',d[~np.isin(d,e)])
        s=np.concatenate([[0],np.cumsum(~np.isin(np.arange(1,len(b)),e+1))]);idx.append(s)
    r,k=idx;H,L=r[-1]+1,k[-1]+1
    acc=np.zeros((H,L,3));cnt=np.zeros((H,L,1));np.add.at(acc,(r[:,None],k[None]),a);np.add.at(cnt,(r[:,None],k[None]),1);p=acc/cnt
    np.save(S+f'petite{n}.npy',np.round(p).astype(np.uint8));np.save(S+f'indices{n}.npy',np.array([r,k],dtype=object),allow_pickle=True)
    v=p.max(2);g=v[(p.max(2)-p.min(2)<6)&(v>3)&(v<252)];h=np.histogram(g,bins=np.arange(0,257))[0];print(H,L,'gris',len(g))
    q=16*(1-(g/255)**1.775);w=np.histogram(q,bins=np.arange(0,16.01,.25))[0];print(w.reshape(16,4))
