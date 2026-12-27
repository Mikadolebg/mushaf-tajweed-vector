"""bords exacts du filet noir des bandeaux : tous ont-ils la même taille, et quelles phases ?"""
import sys;sys.path[:0]=['.','outils']
import json,numpy as np,cv2,collections,glob
from concurrent.futures import ProcessPoolExecutor
def une(n):
    cv2.setNumThreads(1)
    import bandeaux as B
    from source_authentique import page_recalee
    from geometrie import mesurer
    from cadre import trait
    nat,rgb,m,_=page_recalee(n);o=[]
    for b in B.trouver(rgb,mesurer(rgb).interieur):
        X=lambda v:(v-.5)*m[0,0]+m[0,2]+.5;Y=lambda v:(v-.5)*m[1,1]+m[1,2]+.5;x0,y0,x1,y1=X(b[0]),Y(b[1]),X(b[2]),Y(b[3]);r=[]
        def lu(c,z):    # z(d,f) -> bande orientée (rangs, colonnes) du blanc vers le vert
            d=int(np.floor(c))-4;p=np.median(z(d,d+11),0);u,v,e=trait(p,(255,)*3,(0,150,63),(0,0,0));return d+u,v-u,e
        a=int(y0)+14;q=int(y1)-14;g=int(x0)+30;h=int(x0)+300
        l=lu(x0,lambda d,f:nat[a:q,d:f]);hh=lu(y0,lambda d,f:nat[d:f,g:h].transpose(1,0,2));D=int(np.ceil(x1))+4;dd=trait(np.median(nat[a:q,D-11:D][:,::-1],0),(255,)*3,(0,150,63),(0,0,0));E=int(np.ceil(y1))+4;bb=trait(np.median(nat[E-11:E,g:h][::-1],1),(255,)*3,(0,150,63),(0,0,0))
        o.append((n,l[0],hh[0],D-dd[0],E-bb[0],(l[1],hh[1],dd[1]-dd[0],bb[1]-bb[0]),round(max(l[2],hh[2],dd[2],bb[2]),3)))
    return o
if __name__=='__main__':
    P=sorted({s['page'] for s in json.load(open('modeles/signets.json',encoding='utf8'))});P=[p for p in P if p>2]
    with ProcessPoolExecutor(4) as ex:R=[x for r in ex.map(une,P) for x in r]
    json.dump([[int(r[0]),*map(float,r[1:5])] for r in R],open(sys.argv[1],'w'));print(len(R),collections.Counter((round(float(r[3]-r[1])),round(float(r[4]-r[2]))) for r in R))
