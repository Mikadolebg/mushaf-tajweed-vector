import sys;S='sortie/essais/';sys.path[:0]=['.','outils',S]
import gzip,pickle,json,random,time
from pathlib import Path
from ajus import *
SD=float(sys.argv[4]);GAM=1.77
def trous(m):return int((cv2.connectedComponentsWithStats(1-m,connectivity=4)[2][1:,4]>.5*FIN*FIN).sum())-1
def page(n,N,T0):
    nat=cv2.imread(f'cache-authentique/a{n:03d}.png').astype(np.float32);M=np.array(json.load(open(f'cache-authentique/m{n:03d}.json'))['m']);E=1-(nat.min(2)/255)**GAM
    gr=cv2.morphologyEx(((nat.min(2)>150)&(nat.min(2)<185)&(nat.max(2)-nat.min(2)<14)).astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    f=lambda c:(c.astype(np.float64)-.5)*(M[0,0],M[1,1])+(M[0,2],M[1,2])+.5
    pol=pickle.loads(gzip.decompress(Path(f'sortie/page{n:03d}.police').read_bytes()));tr=[[f(c) for c in cs] for cs in pickle.loads(gzip.decompress(Path(f'sortie/page{n:03d}.traces').read_bytes()))]
    bt=[(np.vstack(c).min(0),np.vstack(c).max(0)) for c in tr];par={}
    for mot,rang,note,cs in pol:par.setdefault(mot,[]).append([f(c) for c in cs])
    R=[];V=[];random.seed(n);ks=sorted(par);random.shuffle(ks)
    for i in ks:
        if time.time()>T0 or len(R)>=N:break
        q=np.vstack([c for cs in par[i] for c in cs]);o=np.floor(q.min(0)).astype(int)-4;e=np.ceil(q.max(0)).astype(int)+4;t=(e[1]-o[1],e[0]-o[0])
        if min(o)<0 or e[0]>nat.shape[1] or t[1]>520 or len(par[i])<2:continue
        if gr[o[1]:e[1],o[0]:e[0]].sum()>6:continue
        y=E[o[1]:e[1],o[0]:e[0]];_,mb=cov([[c-o for c in cs] for cs in par[i]],t);sd=cv2.distanceTransform(mb,cv2.DIST_L2,5)-cv2.distanceTransform(1-mb,cv2.DIST_L2,5);be=None
        zone=cv2.dilate((sd>-.6*FIN).astype(np.uint8),np.ones((2*FIN+1,)*2,np.uint8));zone=cv2.resize(zone,(t[1],t[0]),interpolation=cv2.INTER_AREA)>0
        for dl in np.arange(0,1.25,.1):
            v=cv2.resize((sd>-dl*FIN).astype(np.float32),(t[1],t[0]),interpolation=cv2.INTER_AREA);z=np.abs(v-y)[zone].sum()
            if be is None or z<be[0]:be=(z,v,dl)
        mb=(sd>-be[2]*FIN).astype(np.uint8);PA=[[c-o for c in cs] for cs,(u,v) in zip(tr,bt) if (u>o-60).all() and (v<e+60).all() and (v>o).all() and (u<e).all()]
        pad=8;ex=lambda P,s:[[c+s for c in g] for g in P]
        A,ma=cov(PA,t);Y=E[max(0,o[1]-60):e[1]+60,max(0,o[0]-60):e[0]+60];oo=np.array([o[0]-max(0,o[0]-60),o[1]-max(0,o[1]-60)]);D=ex(courbes(affiner(ex(PA,oo),Y,8,.3,SD)),-oo);Dc,md=cov(D,t)
        s=y[zone].sum();e_=[float(np.abs(v-y)[zone].sum()/s) for v in(A,be[1],Dc)];pire=[float(cv2.blur(np.abs(v-y),(3,3))[zone].max()) for v in(A,be[1],Dc)];pl=(Dc>.999)|(Dc<.001);br=float(np.abs(Dc-y)[zone&pl].mean()*zone.sum()/s);R.append([n,i]+e_+pire+[be[2],trous(ma),trous(mb),trous(md),br]);V.append((y,ma,mb,md))
    return R,V
if __name__=='__main__':
    n=int(sys.argv[1]);R,V=page(n,int(sys.argv[2]),time.time()+float(sys.argv[3]));pickle.dump((R,V[:6]),open(S+f'b6_{n}.pkl','wb'));a=np.array(R)
    if len(a):print(n,len(a),'graisse police',np.median(a[:,8]).round(2),'px |','mots | mal rendu % : A',(np.median(a[:,2])*100).round(1),'B',(np.median(a[:,3])*100).round(1),'D',(np.median(a[:,4])*100).round(1),'| pire endroit A',np.median(a[:,5]).round(2),'B',np.median(a[:,6]).round(2),'D',np.median(a[:,7]).round(2))
