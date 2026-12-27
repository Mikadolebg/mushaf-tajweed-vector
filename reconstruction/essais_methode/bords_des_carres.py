import sys,json;sys.path[:0]=['.','outils']
from multiprocessing import Pool
import numpy as np
import reconstruire as R, exactitude as E
from comptes import *
def ancien(comptes,boite,epaisseur):
    x0,y0,x1,y1=boite;s=[]
    for bord,signe,a,b,im in ((x0,-1,y0,y1,comptes),(y0,-1,x0,x1,comptes.T),(x1,1,y0,y1,comptes),(y1,1,x0,x1,comptes.T)):
        milieu=bord+signe*epaisseur/2;m=int(np.floor(milieu));d,f=m-int(np.ceil(epaisseur))-1,m+int(np.ceil(epaisseur))+2
        profil=np.median(im[int(np.ceil(a))+1:max(int(np.floor(b))-1,int(np.ceil(a))+2),d:f],axis=0)/16;plein=np.flatnonzero(profil>=.99)
        if not len(plein):s.append((bord+signe*epaisseur,bord));continue
        g=plein[np.abs(plein+d+.5-milieu).argmin()];h=g
        while g-1 in plein:g-=1
        while h+1 in plein:h+=1
        bas,haut=d+g-(profil[g-1] if g else 0),d+h+1+(profil[h+1] if h+1<len(profil) else 0);s.append((bas,haut) if signe<0 else (haut,bas))
    return s
def page(n):
    p=R.preparer(n);out=[]
    m=p.matrice if hasattr(p,'matrice') else None
    c=E.comptes_noirs(p.native);col=(E.maxi(p.native).astype(int)-E.mini(p.native))>60
    for x,y,l,h,e in p.cadres:
        b=(*R.vers_original((x,y),m),*R.vers_original((x+l,y+h),m));ep=e*m[0,0]
        u,v=ancien(c,b,ep),E.filets_droits(c,b,ep,col);out.append((n,u,v,ep))
    return out
if __name__=='__main__':
    P=[n for n in range(3,605) if json.load(open(f'sortie/page{n:03d}.json',encoding='utf-8'))['dessin']['carres']]
    print(len(P),'pages')
    with Pool(6) as q:L=[c for r in q.imap(page,P,4) for c in r]
    import pickle;pickle.dump(L,open(sys.argv[1],'wb'))
    D=[max(abs(a-b) for a,b in zip(np.ravel(u),np.ravel(v))) for n,u,v,e in L];D=np.array(D)
    print(len(L),'carrés',[(s,int((D>=s).sum())) for s in (.01,.1,.25,.5,1,2,3)])
    for i in np.argsort(-D)[:45]:
        n,u,v,e=L[i];k=[(j,np.round(u[j],2).tolist(),np.round(v[j],2).tolist()) for j in range(4) if np.abs(np.subtract(u[j],v[j])).max()>.05];print(n,round(float(D[i]),2),round(e,2),k)
