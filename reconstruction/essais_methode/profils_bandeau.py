"""bords horizontaux du bandeau en fonction de x (part de la largeur), moyenne sur tous les bandeaux ; unités : px sur hauteur 173.223"""
import cv2,numpy as np,json,sys;sys.path[:0]=['.','outils']
from comptes import lineaire
import cadre as K
S='sortie/essais/'
B=json.load(open(S+'bandeaux.json'));NB=92;F=np.array(K.ARETES);S_=[[[] for _ in range(NB)] for _ in F]
for n,x0,y0,x1,y1 in B:
    a=cv2.imread(f'cache-authentique/a{n:03d}.png')[...,::-1];h,b=K._caler(a,x0,x1,y0,y1);H=b-h;l=x1-x0
    if min(abs(H-v) for v in K.HAUTEURS)>.01:print(n,'non calé');continue
    q=int(h)-4;z=a[q:int(b)+5];e=np.round((1-lineaire(z.max(2))/255)*16)/16
    for i in range(NB):
        g,d=int(x0+l*i/NB)+1,int(x0+l*(i+1)/NB)-1;p=np.median(e[:,g:d],1)
        if (np.abs(e[:,g:d]-p[:,None])>.01).mean(1).max()>.6:pass
        t=K._traits(p,q)
        for k in range(0,8,2):
            u,v=[h+f*H for f in F[k:k+2]]
            for r in t:
                if abs(r[0]-u)<1 and abs(r[1]-v)<1:S_[k][i].append((r[0]-u)*173.223/H);S_[k+1][i].append((r[1]-v)*173.223/H)
M=np.array([[np.mean(v) if len(v)>30 else np.nan for v in s] for s in S_])
np.save(S+'long_ban.npy',M)
np.set_printoptions(linewidth=220,precision=2,suppress=True)
for k in range(8):print(k,M[k])
