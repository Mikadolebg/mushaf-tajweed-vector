import sys;sys.path.insert(0,'outils')
import cv2,numpy as np
from concurrent.futures import ThreadPoolExecutor
from trace import *;from medaillon import *
from pdf import ops_cubiques
S='sortie/essais/'
def med(n):
    a=cv2.imread(S+n)[:,:,::-1];nb,l,st,_=cv2.connectedComponentsWithStats((a.min(2)[262:5315]<128).astype(np.uint8));return [extrait(a,int(x),int(y)+262) for x,y,w,h,_ in st[1:] if 206<=w<=220 and 268<=h<=286]
with ThreadPoolExecutor(6) as ex:L=[g for r in ex.map(med,['full3.png']+[f'pg{p}.png' for p in(5,6,95,245,335,425,515)]) for g in r]
L=[g for g in L if g.shape==TAILLE[::-1]];m=moyenner(L);Z=dict(np.load('modeles/decor.npz'));Z['medaillon']=m;np.savez_compressed('modeles/decor.npz',**Z)
c=tracer(m,aire_min=8);p=[polyligne(k) for k in c];print(len(L),'exemplaires, contours',len(c),'courbes',sum(map(len,c)))
for g in L[:8]+L[-3:]:
    dx,dy=decalage(m,g);r=remplir([q+(dx,dy) for q in p],m.shape)>127;a=g>.5;a[95:195,38:188]=0;print('%.2f,%.2f IoU %.3f'%(dx,dy,(a&r).sum()/(a|r).sum()),end=' | ')
