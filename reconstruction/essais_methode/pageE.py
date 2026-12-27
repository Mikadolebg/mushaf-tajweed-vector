"""Méthode D sur une page entière : toutes les lettres (grises et colorées comprises). Écrit les courbes, la note et les poids."""
import sys;S='sortie/essais/';sys.path[:0]=['.','outils',S]
import gzip,pickle,json,time,zlib
from pathlib import Path
import numpy as np,cv2;cv2.setNumThreads(1)
from trace import _reechantillonner,polyligne
from ajustement import contour_en_cubiques
import os;TOL=float(os.environ.get('TOL','.06'));LI=float(os.environ.get('LI','.7'))
FIN=6;PAS=.35;SD=1.8;GAM=1.775;PR=np.arange(-1.5,1.51,.25)
def masque(polys,t):
    m=np.zeros((t[0]*FIN,t[1]*FIN),np.uint8)
    for g in polys:
        z=np.zeros_like(m);cv2.fillPoly(z,[np.round((c*FIN-.5)*16).astype(np.int32) for c in g],1,shift=4);m|=z
    return m
def red(m,t):return cv2.resize(m.astype(np.float32),(t[1],t[0]),interpolation=cv2.INTER_AREA)
def noyau(s):
    k=int(np.ceil(3*s));g=np.exp(-np.arange(-k,k+1)**2/2/s**2);return g/g.sum(),k
G,KG=noyau(SD/PAS)
def liss(v):
    n=len(v);r=KG//n+1;w=np.concatenate([v]*(2*r+1));return np.convolve(w,G,'same')[r*n:(r+1)*n]
def lire(n):
    nat=cv2.imread(f'cache-authentique/a{n:03d}.png').astype(np.float32);M=np.array(json.load(open(f'cache-authentique/m{n:03d}.json'))['m'])
    f=lambda c:(c.astype(np.float64)-.5)*(M[0,0],M[1,1])+(M[0,2],M[1,2])+.5
    return nat,M,[[f(c) for c in cs] for cs in pickle.loads(gzip.decompress(Path(f'sortie/page{n:03d}.traces').read_bytes()))]
def page(n,tours=8):
    nat,M,T=lire(n);mi=nat.min(2);B=[(np.vstack(c).min(0),np.vstack(c).max(0)) for c in T];lo=np.array([b[0] for b in B]);hi=np.array([b[1] for b in B]);OUT=[];st=np.zeros((3,3));N=0
    for i,g in enumerate(T):
        o=np.maximum(np.floor(lo[i]).astype(int)-5,0);e=np.minimum(np.ceil(hi[i]).astype(int)+5,(nat.shape[1],nat.shape[0]));t=(e[1]-o[1],e[0]-o[0]);z=mi[o[1]:e[1],o[0]:e[0]]
        vo=[[c-o for c in T[j]] for j in np.flatnonzero((lo<e).all(1)&(hi>o).all(1)) if j!=i];mv=masque(vo,t) if vo else np.zeros((t[0]*FIN,t[1]*FIN),np.uint8)
        P=[_reechantillonner(c-o,PAS) for c in g];m0=masque([P],t);c0=red(m0,t);co=c0>.97
        plein=float(np.median(z[co])) if co.sum()>3 else float(z.min());plein=167. if plein>120 else 0.
        y=np.clip((255**GAM-z**GAM)/(255**GAM-plein**GAM),0,1);pres=cv2.dilate(m0,np.ones((3*FIN,)*2,np.uint8));pr=red(pres,t)>0;vv=red(mv,t)
        def ecart(PP):
            m=masque([PP],t);return m,np.where(pr,y-red(m|mv,t),0).astype(np.float32)
        for it in range(tours):
            m,R=ecart(P);Q=[]
            for c in P:
                d=np.roll(c,-2,0)-np.roll(c,2,0);nn=np.stack([d[:,1],-d[:,0]],1);nn/=np.maximum(np.hypot(*nn.T),1e-6)[:,None];q=c+.35*nn
                if m[np.clip((q[:,1]*FIN).astype(int),0,m.shape[0]-1),np.clip((q[:,0]*FIN).astype(int),0,m.shape[1]-1)].mean()>.5:nn=-nn
                X=c[:,None]+PR[None,:,None]*nn[:,None]-.5;v=cv2.remap(R,X[...,0].astype(np.float32),X[...,1].astype(np.float32),cv2.INTER_LINEAR,borderValue=0)
                Q.append(c+np.clip(liss(v.sum(1)*.25),-.35,.35)[:,None]*nn)
            P=Q
        K=[contour_en_cubiques(c,1/PAS,.35,LI,1.6,58.,TOL,0.,.8,1.5) for c in P];OUT.append([[(np.asarray(s)+o) for s in k] for k in K])
        # note sur le domaine propre à ce signe
        dom=pr&(vv<.02);s=y[dom].sum()
        if s>0:
            A_=np.abs(c0-y)[dom].sum();D_=np.abs(red(masque([[polyligne(k) for k in K]],t),t)-y)[dom].sum();cl=0 if plein==0 and max(hi[i]-lo[i])>=22 else 1 if plein==0 else 2;st[cl]+=(s,A_,D_);N+=1
    return OUT,st,N,M
def ops(OUT,M):
    """écriture PDF (dixièmes de px de page), comme dans mes pages"""
    k=np.array([M[0,0],M[1,1]]);d=np.array([M[0,2],M[1,2]]);L=[];seg=0
    for g in OUT:
        for c in g:
            q=[np.round((((s-.5)-d)/k+.5)*10).astype(int) for s in c];L.append('%d %d m'%tuple(q[0][0]))
            for s in q:L.append('%d %d %d %d %d %d c'%tuple(s[1:].ravel()));seg+=1
            L.append('h')
        L.append('f*')
    return '\n'.join(L).encode(),seg
def police(OUT,u=12):
    """mêmes courbes rangées en police CFF (une par page) : octets compressés, plus le texte qui les pose"""
    from fontTools.fontBuilder import FontBuilder;from fontTools.pens.t2CharStringPen import T2CharStringPen;from io import BytesIO
    fb=FontBuilder(1000,isTTF=False);nm=['.notdef'];CS={};mt={'.notdef':(0,0)};p=T2CharStringPen(0,None);CS['.notdef']=p.getCharString();pos=[]
    for i,g in enumerate(OUT):
        a=np.vstack([s for c in g for s in c]);o=np.floor(a.min(0));p=T2CharStringPen(0,None);k=f'g{i}';nm.append(k);mt[k]=(0,0)
        for c in g:
            q=[np.round((s-o)*u).astype(int) for s in c];p.moveTo(tuple(map(int,q[0][0])))
            for s in q:p.curveTo(*[tuple(map(int,v)) for v in s[1:]])
            p.closePath()
        CS[k]=p.getCharString();pos.append(o)
    fb.setupGlyphOrder(nm);fb.setupCharacterMap({});fb.setupCFF('P',{},CS,{});fb.setupHorizontalMetrics(mt);b=BytesIO();T=fb.font['CFF '];d=T.compile(fb.font);tx='\n'.join('1 0 0 1 %d %d Tm <%04x> Tj'%(*map(int,o),i+1) for i,o in enumerate(pos)).encode();return len(zlib.compress(d,9)),len(zlib.compress(tx,9))
if __name__=='__main__':
    n=int(sys.argv[1]);a=time.time();OUT,st,N,M=page(n);b,seg=ops(OUT,M);pickle.dump((OUT,st,N,M.tolist()),open(S+f'pE{n}.pkl','wb'))
    f=zlib.decompress(Path(f'sortie/page{n:03d}.flux').read_bytes()).decode('latin1');s=st.sum(0)
    print(json.dumps({'p':n,'signes':N,'s':round(time.time()-a),'A':round(100-100*s[1]/s[0],2),'D':round(100-100*s[2]/s[0],2),'grises':[round(100-100*st[2][i]/max(st[2][0],1e-9),1) for i in(1,2)],'petits':[round(100-100*st[1][i]/st[1][0],1) for i in(1,2)],'D_Ko':round(len(zlib.compress(b,9))/1e3,1),'seg':seg,'tol':TOL,'li':LI,'police_CFF_Ko':[round(v/1e3,1) for v in police(OUT)],'page_Ko':round(len(zlib.compress(f.encode('latin1'),9))/1e3,1),'police_Ko':round(len(zlib.compress(Path(f'polices-v1/QCF_P{n:03d}.TTF').read_bytes(),9))/1e3,1)}),flush=True)
