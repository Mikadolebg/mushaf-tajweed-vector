import sys;sys.path.insert(0,'outils')
import cv2,numpy as np
from concurrent.futures import ProcessPoolExecutor
from source_pdf import SourcePdf
S='sortie/essais/'
L=[5,6,45,46,95,96,155,156,245,246,335,336,425,426,515,516]
def f(ps):
    s=SourcePdf();o=[]
    for p in ps:
        a=s.page(p);cv2.imwrite(S+f'pg{p}.png',a[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,1])
        o.append((p,a[::8,::8].copy(),a[5380:5904:4,::4].copy(),a[0:420:4,::4].copy()))
    return o
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex: R=[x for r in ex.map(f,[L[i::4] for i in range(4)]) for x in r]
    R.sort(key=lambda r:r[0]);g=[cv2.cvtColor(r[2],cv2.COLOR_RGB2GRAY).astype(np.float32) for r in R]
    # decalage par rapport a la page 5
    for k,(p,_,leg,haut) in enumerate(R):
        (dx,dy),c=cv2.phaseCorrelate(g[0],g[k]);h=cv2.cvtColor(haut,cv2.COLOR_RGB2GRAY).astype(np.float32);h0=cv2.cvtColor(R[0][3],cv2.COLOR_RGB2GRAY).astype(np.float32)
        (hx,hy),c2=cv2.phaseCorrelate(h0,h);print(p,'bas dx %.1f dy %.1f (%.2f)'%(dx*4,dy*4,c),'haut dx %.1f dy %.1f (%.2f)'%(hx*4,hy*4,c2))
    cv2.imwrite(S+'bandes.png',np.vstack([np.hstack([R[k][3],R[k+1][3]]) for k in (0,2,6)]+[np.hstack([R[k][2],R[k+1][2]]) for k in (0,6)])[:,:,::-1])
