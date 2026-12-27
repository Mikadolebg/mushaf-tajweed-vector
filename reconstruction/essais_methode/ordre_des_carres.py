"""carrés d'arrêt : l'encre colorée passe-t-elle sur le filet ? et combien de lettres touchent un filet"""
import sys;S='sortie/essais/';sys.path[:0]=['.','outils']
import numpy as np,cv2,reconstruire as R
from exactitude import comptes_noirs,filets_droits
from canaux import maxi,mini
from concurrent.futures import ProcessPoolExecutor
def un(n):
    p=R.preparer(n);nat=p.native;C=comptes_noirs(nat);ch=maxi(nat).astype(int)-mini(nat);r=[]
    for x,y,l,h,e in p.cadres:
        (a,b),(c,d)=R.vers_original((x,y),p.matrice),R.vers_original((x+l,y+h),p.matrice)
        co=filets_droits(C,(a,b,c,d),e*p.matrice[0,0]);G=[v[0] for v in co];I=[v[1] for v in co]
        x0,y0,x1,y1=[int(np.floor(v)) for v in G[:2]]+[int(np.ceil(v)) for v in G[2:]]
        # px pleinement dans le filet
        pl=np.zeros(C.shape,bool);pl[int(np.ceil(G[1])):int(G[3]),int(np.ceil(G[0])):int(G[2])]=True
        pl[int(np.floor(I[1])):int(np.ceil(I[3])),int(np.floor(I[0])):int(np.ceil(I[2]))]=False
        col=pl&(ch>60);cl=pl&(C<12)&(ch<=60)
        # encre juste dehors, à 1 px
        de=np.zeros(C.shape,bool);de[y0-2:y1+2,x0-2:x1+2]=True;de[y0-1:y1+1,x0-1:x1+1]=False
        touche=de&(mini(nat)<120)
        r.append((n,x0,y0,x1-x0,y1-y0,int(pl.sum()),int(col.sum()),int(cl.sum()),int(touche.sum()),int((touche&(ch>60)).sum()),[round(float(g%1),2) for g in G],[round(float(g%1),2) for g in I]))
    return r
if __name__=='__main__':
    P=list(range(3,604,9))
    with ProcessPoolExecutor(3) as ex: T=[q for r in ex.map(un,P) for q in r]
    print(len(T),'carrés sur',len(P),'pages ; filet recouvert de couleur :',sum(q[6]>0 for q in T),'; clair :',sum(q[7]>0 for q in T),'; encre à 1 px :',sum(q[8]>0 for q in T),'dont colorée',sum(q[9]>0 for q in T))
    for q in T:
        if q[6] or q[7] or q[9]:print(q)
