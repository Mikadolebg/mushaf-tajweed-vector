"""frontières entre deux couleurs d'un même trait : droite ajustée sur les px pleins d'origine"""
import sys;S='sortie/essais/';sys.path[:0]=['.','outils']
import numpy as np,cv2,gzip,pickle,reconstruire as R
from couleurs import *
from couleurs import _limites,_partage
from comptes import lineaire,GAMMA
from source_authentique import page_recalee
Y=np.array([.299,.587,.114])
G=(np.arange(4)+.5)/4
def part(px,ci,cj):
    t=np.linspace(0,1,65)[:,None];li,lj=[lineaire(np.array(c,np.uint8)).astype(float)/255 for c in(ci,cj)]
    m=((li*(1-t)+lj*t)**(1/GAMMA)*255);y=m@Y
    if abs(y[-1]-y[0])<20:return None
    v=px.astype(float)@Y
    return np.interp(v,y,t[:,0]) if y[-1]>y[0] else np.interp(v,y[::-1],t[::-1,0])
def modele(q,th,d):
    gx,gy=np.meshgrid(G,G);s=(q[:,0,None]+gx.ravel())*np.cos(th)+(q[:,1,None]+gy.ravel())*np.sin(th)-d
    return s
def ajuste(q,t):
    c=q.mean(0)+.5;best=None
    for th in np.arange(0,2*np.pi,np.pi/24):
        s=modele(q-c,th,0)
        for d in np.arange(-3,3.01,.25):
            e=((s>d).mean(1)-t);k=(e*e).sum()
            if best is None or k<best[0]:best=(k,th,d)
    _,th,d=best
    f=lambda v:float((((modele(q-c,v[0],0)>v[1]).mean(1)-t)**2).sum());v=(th,d);k=f(v);pa,pd=np.pi/48,.125
    while pd>.01:
        cand=min((f((v[0]+i*pa,v[1]+j*pd)),i,j) for i in(-1,0,1) for j in(-1,0,1))
        if cand[0]<k-1e-9:k=cand[0];v=(v[0]+cand[1]*pa,v[1]+cand[2]*pd)
        else:pa/=2;pd/=2
    e=(modele(q-c,v[0],0)>v[1]).mean(1)-t
    return v[0],v[1],c,e
if __name__=='__main__':
    tot=[]
    for n in map(int,sys.argv[1:]):
        nat,rgb,m,_=page_recalee(n);T=pickle.loads(gzip.decompress(open(f'sortie/page{n:03d}.traces','rb').read()))
        for cs in T:
            a=np.vstack(cs);x0,y0=np.floor(a.min(0)).astype(int)-12;x1,y1=np.ceil(a.max(0)).astype(int)+12;x0,y0=max(x0,0),max(y0,0)
            zone=rgb[y0:y1,x0:x1];mq=np.zeros(zone.shape[:2],np.uint8);cv2.fillPoly(mq,[np.round((c-(x0,y0)-.5)*16).astype(np.int32) for c in cs],1,shift=4);mq=mq>0
            if est_grise(zone,mq):continue
            prof=cv2.distanceTransform(mq.astype(np.uint8),cv2.DIST_L2,5);loc=cv2.dilate(prof,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)));co=mq&(prof>=np.minimum(4,.55*loc));idx=classer(zone);V={k:int((co&(idx==k)).sum()) for k in np.unique(idx[co])}
            surs={}
            for k in V:
                z=(co&(idx==k)).astype(np.uint8);nb,_,st,_=cv2.connectedComponentsWithStats(z);g=max((st[i,4] for i in range(1,nb)),default=0)
                if k==max(V,key=V.get) or (g>=AIRE_MIN and g>=AIRE_SURE):surs[k]=z
            if len(surs)<2:continue
            cles=sorted(surs,key=lambda k:-V[k]);carte=_limites(_partage(surs,cles),cles,zone,mq)
            for i in range(len(cles)):
                for j in range(i+1,len(cles)):
                    A,B=[(carte==q)&mq for q in(i,j)];fr=(cv2.dilate(A.astype(np.uint8),np.ones((3,3)))>0)&B;nb,lab,st,ce=cv2.connectedComponentsWithStats(fr.astype(np.uint8),connectivity=8)
                    for c in range(1,nb):
                        if st[c,4]<4:continue
                        yy,xx=np.nonzero(lab==c);P=R.vers_original(np.column_stack([xx+x0+.5,yy+y0+.5]),m)
                        u0,v0=np.floor(P.min(0)-3).astype(int);u1,v1=np.ceil(P.max(0)+3).astype(int);u,v=np.meshgrid(np.arange(u0,u1),np.arange(v0,v1));q=np.column_stack([u.ravel(),v.ravel()])
                        d=np.sqrt(((q[:,None]+.5-P[None])**2).sum(-1)).min(1);pg=np.round(R.vers_page(q+.5,m)-(x0,y0)-.5).astype(int);ok=(d<2.6)&(prof[np.clip(pg[:,1],0,prof.shape[0]-1),np.clip(pg[:,0],0,prof.shape[1]-1)]>2.9)
                        q=q[ok]
                        t=part(nat[q[:,1],q[:,0]],PALETTE[NOMS[cles[i]]],PALETTE[NOMS[cles[j]]]) if len(q)>=6 else None
                        if t is None:tot.append((n,NOMS[cles[i]],NOMS[cles[j]],len(q),None));continue
                        th,dd,c0,e=ajuste(q.astype(float),t)
                        tot.append((n,NOMS[cles[i]],NOMS[cles[j]],len(q),round(np.degrees(th)%180,1),round(float(np.sqrt((e**2).mean())),3),round(float(np.abs(e).max()),2),(P.mean(0)).round().astype(int).tolist(),round(float((c0@[np.cos(th),np.sin(th)]+dd)),2)))
    pickle.dump(tot,open(S+'front.pkl','wb'))
    ok=[q for q in tot if len(q)>5];print(len(tot),'frontières ;',len(ok),'ajustées ; rms',np.percentile([q[5] for q in ok],[10,25,50,75,90,95]).round(3))
    an=np.array([q[4] for q in ok]);print('verticales (±1°)',np.mean(np.minimum(an,180-an)<1),'horizontales',np.mean(abs(an-90)<1));print(np.histogram(an,18,(0,180))[0])
    for q in sorted(ok,key=lambda q:-q[5])[:25]:print(q)
    print([q for q in tot if len(q)==5][:20])
