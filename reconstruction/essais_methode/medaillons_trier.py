import pickle,numpy as np,cv2
S='sortie/essais/'
T=pickle.load(open(S+'meds.pkl','rb'));T=[(*t[:7],t[7].astype(np.float32)/16) for t in T]
# recalage au centre exact de l'anneau (sous-pixel) et à la taille nominale, puis médiane par taille
L=np.array([t[3] for t in T]);H=np.array([t[4] for t in T]);print('largeurs',np.percentile(L,[0,1,5,25,50,75,95,99,100]),'hauteurs',np.percentile(H,[0,1,50,99,100]))
N=[];W,Hh=240,304
for t in T:
    n,a,b,l,h,u,v,z=t;M=np.float32([[l/200,0,a-u-20*l/200-.5+.5*l/200],[0,h/260,b-v-22*h/260-.5+.5*h/260]]);N.append(cv2.warpAffine(z,M,(W,Hh),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP))
N=np.stack(N);med=np.median(N[::4],0);np.save(S+'med_med.npy',med)
# recalage fin
R=[];K3=np.ones((5,5),np.uint8);haut=cv2.dilate(med,K3)
bas=cv2.erode(med,K3);interieur=np.zeros((Hh,W),np.uint8);
lib=(med<.1).astype(np.uint8);nb,lab,st,_=cv2.connectedComponentsWithStats(lib,connectivity=4);c=lab[Hh//2,28+16] ;
for y,x in ((Hh//2,60),(Hh//2,120),(Hh//2,180),(120,120),(180,120)):
    if lib[y,x]:interieur|=(lab==lab[y,x]).astype(np.uint8)
sil=cv2.dilate((med>.3).astype(np.uint8),K3);ext=sil.copy();cv2.floodFill(ext,None,(0,0),2);dedans=(ext!=2)
chiffres=cv2.dilate(interieur,np.ones((9,9),np.uint8))>0
print('interieur',interieur.sum(),'px')
cv2.imwrite(S+'medgab.png',np.hstack([255-med*255,interieur*255.,dedans*255.]))
an=dedans&~chiffres;coeur=cv2.erode(interieur,np.ones((9,9),np.uint8))>0;P=[]
for t,z in zip(T,N):
    trop=np.where(an,np.maximum(z-haut-.25,0),0).sum();manque=np.where(an,np.maximum(bas-z-.25,0),0).sum()
    q=((z>.12)&(interieur>0)).astype(np.uint8);nb,lab,st,ce=cv2.connectedComponentsWithStats(q,connectivity=8);ta=[]
    for i in range(1,nb):
        m=lab==i;e=float(z[m].sum()/4.2)
        if .3<e<24 and (m&coeur).sum()>.5*m.sum():ta.append((int(ce[i][0]),int(ce[i][1]),round(e,1)))
    P.append((float(trop),float(manque),ta))
import json
noir=np.array([p[0]>1000 for p in P]);print('bas noir :',noir.sum(),'pages',sorted({T[i][0] for i in np.flatnonzero(noir)})[:60])
F=np.zeros(len(P));DET={}
for g in (np.flatnonzero(noir),np.flatnonzero(~noir)):
    for taille in (0,1):
        gg=[i for i in g if (T[i][3]>93.5)==bool(taille)]
        if len(gg)<8:print('peu',len(gg));continue
        m=np.median(N[gg[::max(1,len(gg)//400)]],0);H_=cv2.dilate(m,K3);B_=cv2.erode(m,K3)
        for i in gg:
            d=np.where(an,np.maximum(N[i]-H_-.2,0)+np.maximum(B_-N[i]-.2,0),0);F[i]=d.sum()
print('écart d\'anneau',np.percentile(F,[50,90,99,99.5,99.9]).round(1));o=np.argsort(-F)[:35];print([(T[i][0],round(T[i][1]),round(T[i][2]),round(F[i],1)) for i in o])
RT={}
for i,p in enumerate(P):
    for X,Y,e in p[2]:
        if e<8:
            n,a_,b_,l,h=T[i][:5];x=a_+(X+.5-20)*l/200;y=b_+(Y+.5-22)*h/260;RT.setdefault(n,[]).append((round(x,1),round(y,1),e))
print(sum(map(len,RT.values())),'poussières',RT);json.dump(RT,open(S+'poussieres.json','w'))
def pl(L,f):
    v=[]
    for i in L:
        z=(255-np.clip(N[i],0,1)*255).astype(np.uint8);z=cv2.cvtColor(z,cv2.COLOR_GRAY2BGR);cv2.putText(z,f'{T[i][0]} {T[i][1]:.0f},{T[i][2]:.0f}',(2,12),0,.42,(0,0,220),1);v.append(z)
    while len(v)%7:v.append(np.zeros_like(v[0]))
    cv2.imwrite(S+f,np.vstack([np.hstack(v[k:k+7]) for k in range(0,len(v),7)]))
pl(list(o),'medpb.png')
