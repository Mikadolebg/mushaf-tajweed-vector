import sys;sys.path[:0]=['.','outils']
import numpy as np,cv2,reconstruire_ouverture as O
from interprete import Livre,rendre_page
from dedouble import dedoubler
np.set_printoptions(linewidth=220,precision=3,suppress=True)
S='sortie/essais/';G=1.775;k=4;R=2
def donnees(n,D):
    z=dedoubler(O.SourceAuthentique().brute(n))[0];np.save(S+f'petite{n}.npy',z);m,_=O.recaler(z,O.SourcePdf().page(n));M=np.array(m)*k;M[:,2]=np.array(m)[:,2]*k+(k-1)/2
    t=rendre_page(Livre(f'{D}/page{n:03d}.pdf'),0,M,(z.shape[0]*k,z.shape[1]*k),5904).lineaire().astype(np.float32)
    f=lambda x,y:(int(m[0,0]*x+m[0,2]),int(m[1,1]*y+m[1,2]));(x0,y0),(x1,y1)=f(700,1640),f(2890,4480)
    a=z.astype(np.float32)/255;A=a[y0:y1,x0:x1];col=cv2.dilate(((A.max(2)-A.min(2))>.05).astype(np.uint8),np.ones((9,9)))>0
    return A.max(2),t[y0*k:y1*k,x0*k:x1*k].max(2),~col
for n in (1,2):
    A,T,ok=donnees(n,S+'essai')
    for dom in ('affiche','lineaire'):
        W=np.clip(T,0,1);W=W**(1/G) if dom=='affiche' else W;B=A if dom=='affiche' else A**G
        W=cv2.blur(W,(2,2)) if False else W
        w=2*R+1;H,L=A.shape;I=cv2.integral(W,ddepth=cv2.CV_64F) if False else None
        # descripteurs : sous-pixels k×k de la fenêtre (2R+1)²
        U=W.reshape(H,k,L,k).transpose(0,2,1,3).reshape(H,L,k*k)
        lo=cv2.erode(W.reshape(H,k,L,k).min((1,3)),np.ones((3,3)));hi=cv2.dilate(W.reshape(H,k,L,k).max((1,3)),np.ones((3,3)))
        bord=ok&(hi-lo>.05);bord[:R]=bord[-R:]=False;bord[:,:R]=bord[:,-R:]=False;y,x=np.nonzero(bord)
        X=np.concatenate([U[y+i,x+j] for i in range(-R,R+1) for j in range(-R,R+1)],1).astype(np.float64);Y=B[y,x].astype(np.float64)
        X1=np.c_[X,np.ones(len(X))];N=X1.T@X1+np.eye(X1.shape[1])*30;h=np.linalg.solve(N,X1.T@Y);e=X1@h-Y
        K=h[:-1].reshape(w,w,k,k).transpose(0,2,1,3).reshape(w*k,w*k)
        print(n,dom,'points',len(Y),'rms',round(float(np.sqrt((e**2).mean())),4),'>.1',round(float((np.abs(e)>.1).mean()),4),'>.2',round(float((np.abs(e)>.2).mean()),4),'somme',round(float(K.sum()),3),'cste',round(float(h[-1]),3))
        print('   vertical  ',K.sum(1).reshape(w,k).sum(1),' fin',K.sum(1));print('   horizontal',K.sum(0).reshape(w,k).sum(1),' fin',K.sum(0))
