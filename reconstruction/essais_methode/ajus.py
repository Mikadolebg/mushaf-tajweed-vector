"""D : courbes lisses déplacées le long de leur normale jusqu'à redonner les gris de l'éditeur"""
import sys;S='sortie/essais/';sys.path[:0]=['.','outils',S]
import numpy as np,cv2;cv2.setNumThreads(1)
from trace import _reechantillonner,polyligne
from ajustement import contour_en_cubiques
FIN=8
def cov(polys,t):
    h,w=t;m=np.zeros((h*FIN,w*FIN),np.uint8)
    for g in polys:
        z=np.zeros_like(m);cv2.fillPoly(z,[np.round((c*FIN-.5)*16).astype(np.int32) for c in g],1,shift=4);m|=z
    return cv2.resize(m.astype(np.float32),(w,h),interpolation=cv2.INTER_AREA),m
def liss(v,s):
    k=int(np.ceil(3*s));g=np.exp(-np.arange(-k,k+1)**2/2/s**2);g/=g.sum();n=len(v);r=k//n+1;w=np.concatenate([v]*(2*r+1));return np.convolve(w,g,'same')[r*n:(r+1)*n]
def affiner(polys,y,tours=5,pas=.3,sd=1.3):
    P=[[_reechantillonner(c,pas) for c in g] for g in polys];t=y.shape;pr=np.arange(-1.5,1.51,.25)
    for it in range(tours):
        c0,m=cov(P,t);R=(y-c0).astype(np.float32);N=[]
        for g in P:
            G=[]
            for c in g:
                d=np.roll(c,-2,0)-np.roll(c,2,0);n=np.stack([d[:,1],-d[:,0]],1);n/=np.maximum(np.hypot(*n.T),1e-6)[:,None]
                q=c+.35*n;ix=np.clip((q[:,0]*FIN).astype(int),0,m.shape[1]-1);iy=np.clip((q[:,1]*FIN).astype(int),0,m.shape[0]-1)
                if m[iy,ix].mean()>.5:n=-n                         # vers le blanc
                X=c[:,None]+pr[None,:,None]*n[:,None]-.5;v=cv2.remap(R,X[...,0].astype(np.float32),X[...,1].astype(np.float32),cv2.INTER_LINEAR,borderValue=0)
                dep=liss(v.sum(1)*.25,sd/pas);G.append(c+np.clip(dep,-.35,.35)[:,None]*n)
            N.append(G)
        P=N
    return P
def courbes(P,pas=.3):
    """repasse en Béziers lisses"""
    return [[polyligne(contour_en_cubiques(c,1/pas,.35,.7,1.6,58.,.06,0.,.8,1.5)) for c in g] for g in P]
