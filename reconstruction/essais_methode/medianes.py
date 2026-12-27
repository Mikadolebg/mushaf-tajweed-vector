"""médiane sans bruit du décor de chaque famille (jusqu'à 25 pages)"""
import cv2,numpy as np,json,sys
from concurrent.futures import ThreadPoolExecutor
S='sortie/essais/';cv2.setNumThreads(2);F=sorted(json.load(open(S+'familles.json')),key=lambda f:-len(f))[:7]
def fam(k):
    f=F[k];b0=max({tuple(b) for _,b in f},key=lambda b:sum(tuple(q)==b for _,q in f));P=[n for n,b in f if tuple(b)==b0];P=P[::max(1,len(P)//21)][:21];Z=np.stack([cv2.imread(f'cache-authentique/a{n:03d}.png') for n in P]);m=np.empty(Z.shape[1:],np.uint8)
    for y in range(0,Z.shape[1],64):m[y:y+64]=np.median(Z[:,y:y+64],0)
    cv2.imwrite(S+f'fam{k}.png',m);json.dump(dict(pages=P,boite=b0),open(S+f'fam{k}.json','w'));return k,b0,len(P)
with ThreadPoolExecutor(2) as ex:
    for r in ex.map(fam,range(7)):print(r,flush=True)
