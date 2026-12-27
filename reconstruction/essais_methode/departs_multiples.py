"""insiste.py pages... : reprend les groupes mal ajustés avec plusieurs départs, compare"""
import sys,time;sys.path[:0]=['.','outils']
import numpy as np,cv2
import reconstruire as R, exactitude as E
from rapide import ajuster_groupes
from noeuds import premiers_noeuds,en_cubiques,PLI
PRIS={}
_a=E.affiner_signes
def note(c,s,l,*k):
    r=_a(c,s,l,*k);PRIS.setdefault('L',[]).append((c,s,l,r));return r
E.affiner_signes=note
def grappes(e,vus,mini=20,seuil=3):
    m=(np.abs(e)>=seuil)&vus;k,lab,st,_=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8)
    t=np.bincount(lab.ravel(),np.abs(e).ravel().astype(float),k)
    return [(int(t[i]),*st[i,:4]) for i in range(1,k) if t[i]>=mini]
def noeuds_de(contours,G,lisse=True,couper=True):
    """noeuds (sens,n) de contours en cubiques, coupés près des grappes G"""
    A=[float(np.sum(c[:,0,0]*np.roll(c[:,0,1],-1)-np.roll(c[:,0,0],-1)*c[:,0,1])) for c in contours];sens=float(np.sign(A[int(np.argmax(np.abs(A)))]));out=[]
    for q in contours:
        q=np.asarray(q);N=[]
        def pres(p,d=2.5):return any(x-d<=p[0]<=x+l+d and y-d<=p[1]<=y+h+d for _,x,y,l,h in G)
        P=[]
        for s in q:
            t=np.linspace(0,1,9)[:,None];pts=(1-t)**3*s[0]+3*t*(1-t)**2*s[1]+3*t*t*(1-t)*s[2]+t**3*s[3]
            if couper and any(pres(p) for p in pts) and np.hypot(*(s[3]-s[0]))>2.2:
                a,b,c,d=s;ab,bc,cd=(a+b)/2,(b+c)/2,(c+d)/2;abc,bcd=(ab+bc)/2,(bc+cd)/2;m=(abc+bcd)/2;P+=[np.array([a,ab,abc,m]),np.array([m,bcd,cd,d])]
            else:P.append(s)
        q=np.array(P);p=np.roll(q,1,0);d,e=q[:,1]-q[:,0],p[:,3]-p[:,2]
        so,en=np.arctan2(d[:,1],d[:,0]),np.arctan2(e[:,1],e[:,0]);pli=np.angle(np.exp(1j*(so-en)));vif=np.abs(pli)>1e-3
        if lisse:vif&=~np.array([pres(x) for x in q[:,0]])
        moy=en+pli/2
        out.append((sens,np.column_stack([q[:,0],np.where(vif,so,moy),np.where(vif,en,moy),np.maximum(np.hypot(*d.T),.05),np.maximum(np.hypot(*e.T),.05),vif])))
    return out
def note_(e,d):return float((np.maximum(np.abs(e[d].astype(float))-1,0)**2).sum())
for n in map(int,sys.argv[1:]):
    PRIS.clear();p=R.preparer(n);L,_=R.lettres_tracees(p);R.affiner_lettres(p,L,cadres=p.cadres)
    for c,s,l,(cb,e,v) in PRIS['L']:
        G=grappes(e,v)
        if not G:continue
        lab,boites,groupes=E.grouper(l,c.shape);lots=[];info=[]
        for g in groupes:
            x0,y0=np.min([boites[i][:2] for i in g],0);x1,y1=np.max([boites[i][2:] for i in g],0);z=(slice(y0,y1),slice(x0,x1))
            H=[(t,x-x0,y-y0,w,h) for t,x,y,w,h in G if (np.isin(lab[y:y+h,x:x+w],[i+1 for i in g])).any()]
            if not H:continue
            dom=E.domaine_de(c[z],s[z],lab[z],[i+1 for i in g])
            info.append((g,z,dom,H,note_(e[z],dom)))
        V={'coupe_lisse':(E.REGLAGES,lambda i:noeuds_de([k-(info_x) for k in cb[i]],H_)),}
        def lots_(f):return [(c[z],dom,[(a,*q) for a,i in enumerate(g) for q in f(i,z,H)]) for g,z,dom,H,_ in info]
        o=lambda z:(z[1].start,z[0].start)
        B=(.3,1,1,4,14,6,0,.02,5)
        F=lambda i,z,H:premiers_noeuds([k-o(z) for k in l[i]]);F2=lambda i,z,H:premiers_noeuds([k-o(z) for k in l[i]],.4);K=lambda i,z,H:noeuds_de([k-o(z) for k in cb[i]],H)
        essais={'base':(B,F),'v5 p6':((.3,1,1,6,20,8,0,.02,5),F),'s.1 v5 p6':((.1,1,1,6,20,8,0,.02,5),F),'s.1 v2 p6':((.1,1,1,6,20,8,0,.02,2),F),'s.3 v1 p6':((.3,1,1,6,20,8,0,.02,1),F),'s.1 v1 p6':((.1,1,1,6,20,8,0,.02,1),F),'s.1 v1 p8 t40':((.1,1,1,8,40,14,0,.02,1),F),'s.1 v2 .4':((.1,1,1,6,20,8,0,.02,2),F2),'s.1 v1 .4':((.1,1,1,6,20,8,0,.02,1),F2),'s.1v1 coupe':((.1,1,1,6,20,8,0,.02,1),K)}
        print('page',n,'groupes',len(info),'avant',[round(x[4]) for x in info])
        for nom,(r,f) in essais.items():
            t=time.time();S=ajuster_groupes(lots_(f),r,2);print('  %-16s'%nom,[round(note_(e2,x[2])) for (_,e2),x in zip(S,info)],round(time.time()-t,1),'s')
        print('   zones',[[(int(z[1].start+h[1]),int(z[0].start+h[2]),h[0]) for h in H] for _,z,_,H,_ in info])
