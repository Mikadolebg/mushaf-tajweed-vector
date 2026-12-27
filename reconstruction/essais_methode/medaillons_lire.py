"""tous les médaillons du livre : taches, manques, traits parasites"""
import sys,pickle;S='sortie/essais/';sys.path[:0]=['.','outils']
import numpy as np,cv2
from concurrent.futures import ProcessPoolExecutor
from priorite import discret,ceder
def un(n):
    import reconstruire as R
    from exactitude import comptes_noirs
    p=R.preparer(n);C=comptes_noirs(p.native);r=[]
    for x,y,l,h in p.med:
        (a,b),(c,d)=R.vers_original((x,y),p.matrice),R.vers_original((x+l,y+h),p.matrice);cx,cy=(a+c)/2,(b+d)/2;u,v=int(round(cx-60)),int(round(cy-76))
        z=np.zeros((152,120),np.int16);v0,u0=max(v,0),max(u,0);q=C[v0:v+152,u0:u+120];z[v0-v:v0-v+q.shape[0],u0-u:u0-u+q.shape[1]]=q
        r.append((n,round(float(a),1),round(float(b),1),round(float(c-a),1),round(float(d-b),1),u,v,z.astype(np.int8)))
    return r
if __name__=='__main__':
    ceder()
    with ProcessPoolExecutor(7,initializer=discret) as ex:T=[q for r in ex.map(un,range(3,605)) for q in r]
    pickle.dump(T,open(S+'meds.pkl','wb'));print(len(T),'médaillons')
