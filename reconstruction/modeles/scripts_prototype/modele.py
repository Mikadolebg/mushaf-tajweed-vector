import sys,pickle;sys.path.insert(0,'outils')
import cv2,numpy as np
from concurrent.futures import ThreadPoolExecutor
S='sortie/essais/'
t,c,_=pickle.load(open(S+'dec.pkl','rb'));M=cv2.imread(S+'maitre.png')[:,:,::-1]
def med(n):
    a=cv2.imread(S+n);nb,l,st,_=cv2.connectedComponentsWithStats((a.min(2)[262:5315]<128).astype(np.uint8));o=[]
    for x,y,w,h,_ in st[1:]:
        if 206<=w<=220 and 268<=h<=286:
            y+=262;g=1-a[y-6:y+h+6,x-6:x+w+6].max(2).astype(np.float32)/255;o.append(cv2.resize(g,(225,289),interpolation=cv2.INTER_CUBIC))
    return o
with ThreadPoolExecutor(6) as ex:L=[g for r in ex.map(med,['full3.png']+[f'pg{p}.png' for p in(5,6,95,245,335,425,515)]) for g in r]
A=np.stack(L);m=np.median(A,0);m[106:186,46:180]=0;m=cv2.GaussianBlur(m,(0,0),.6)
print('medaillons moyennes',len(L));cv2.imwrite(S+'med.png',cv2.resize((255*(1-m)).clip(0,255).astype(np.uint8),None,fx=3,fy=3))
np.savez_compressed('modeles/decor.npz',tuile=t,coin=c,legende=M[5395:5730],medaillon=m)
