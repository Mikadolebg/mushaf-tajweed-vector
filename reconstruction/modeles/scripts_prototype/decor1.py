import sys,pickle;sys.path.insert(0,'outils')
import cv2,numpy as np
from trace import *;from couches import *
S='sortie/essais/'
Z=np.load(S+'tuiles.npz');M=cv2.imread(S+'maitre.png')
t=(Z['H'][18:338]+Z['B'][18:338])/2;t=np.roll(t,146,1);t=(t+np.roll(t[:,::-1],1,1))/2;t=t.clip(0,255).astype(np.uint8)[:,:,::-1].copy()   # 320x292, colonnette aux bords
c=[M[181:281,0:100],M[181:281,3504:3604][:,::-1],M[5300:5400,0:100][::-1],M[5300:5400,3504:3604][::-1,::-1]]
c=np.stack(c).astype(np.float32);c=(c+c.transpose(0,2,1,3))/2;c=c.mean(0).clip(0,255).astype(np.uint8)[:,:,::-1]
c=cv2.resize(c,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)
C=[(5,184,250),(166,140,84),(245,163,66),(253,249,238),(219,120,18)]
def rendu(co,taille,fond):
    o=np.full(taille+(3,),fond,np.float32)
    for col,k in co:
        a=rasteriser(k,taille)[:,:,None]/255.;o=o*(1-a)+np.array(col)*a
    return o.astype(np.uint8)
tt=np.hstack([t,t,t])
T=couches(tt,C,2.0,60);K=couches(c,C,2.0,60)
print('tuile',[(len(k),sum(map(len,k))) for _,k in T],'coin',[(len(k),sum(map(len,k))) for _,k in K])
v=np.hstack([tt,rendu(T,tt.shape[:2],C[0])]);w=np.hstack([c,rendu(K,c.shape[:2],C[0])]);w=cv2.copyMakeBorder(w,0,0,0,v.shape[1]-w.shape[1],cv2.BORDER_CONSTANT,value=(255,)*3)
cv2.imwrite(S+'dec.png',np.vstack([v,w])[:,:,::-1]);pickle.dump((t,c,C),open(S+'dec.pkl','wb'))
