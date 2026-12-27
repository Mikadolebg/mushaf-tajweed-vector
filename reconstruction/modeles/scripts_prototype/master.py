import cv2,numpy as np
from concurrent.futures import ThreadPoolExecutor
S='sortie/essais/'
L=[5,6,3,245,246,335,336,425,426,515,516]
cv2.setNumThreads(2)
def masque(g):
    g=g.copy();g[290:5320,100:3500]=255;g[100:290,380:900]=255;g[100:290,2700:3200]=255;g[5715:]=230;return g
with ThreadPoolExecutor(6) as ex: I=list(ex.map(lambda p:cv2.imread(S+(f"pg{p}.png" if p!=3 else "full3.png")),L))
ref=masque(cv2.cvtColor(I[0],cv2.COLOR_BGR2GRAY)).astype(np.float32)
def al(a):
    g=masque(cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)).astype(np.float32)
    (dx,dy),c=cv2.phaseCorrelate(ref[::1,::1],g);M=np.float32([[1,0,dx],[0,1,dy]])
    b=cv2.warpAffine(a,M,(a.shape[1],a.shape[0]),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
    e=np.abs(masque(cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)).astype(np.float32)-ref);return (round(dx,2),round(dy,2),round(c,2),round(float(e[:,:75].mean()),1),round(float(e[5330:5380].mean()),1),round(float(e[:,3530:3590].mean()),1)),b
with ThreadPoolExecutor(4) as ex:R=list(ex.map(al,I))
for p,(r,_) in zip(L,R):print(p,r)
B=[b for _,b in R]
def bande(k):return np.median(np.stack([b[k:k+246] for b in B]).astype(np.uint8),0).astype(np.uint8)
with ThreadPoolExecutor(4) as ex: M=np.vstack(list(ex.map(bande,range(0,5904,246))))
cv2.imwrite(S+'maitre.png',M)
B2=[b for p,b in zip(L,B) if p!=3]
def bande(k):return np.median(np.stack([b[k:k+246] for b in B2]).astype(np.uint8),0).astype(np.uint8)
with ThreadPoolExecutor(4) as ex: M=np.vstack(list(ex.map(bande,range(0,5904,246))))
cv2.imwrite(S+'maitre.png',M)
def prof(v,o=0):
    v=v.astype(int);out=[];i=0
    while i<len(v):
        j=i
        while j+1<len(v) and np.abs(v[j+1]-v[i]).max()<22:j+=1
        if j-i>=3:out.append((i+o,j+o,tuple(int(x) for x in v[(i+j)//2][::-1])))
        i=j+1
    return out
med=lambda y0,y1,x0,x1,ax:np.median(M[y0:y1,x0:x1],ax)
print('haut x=1500..2300',prof(med(120,300,1500,2300,1),120))
print('bas',prof(med(5290,5760,1500,1790,1),5290))
print('gauche',prof(med(1000,4500,0,130,0)));print('droite',prof(med(1000,4500,3480,3604,0),3480))
print('entete y=200 gauche',prof(med(180,190,380,940,0),380));print('entete droite',prof(med(180,190,2650,3250,0),2650))
print('entete vertical',prof(med(120,300,440,460,1),120))
print('legende y=5405..5415',prof(med(5405,5415,0,3604,0)))
