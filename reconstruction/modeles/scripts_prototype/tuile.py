import cv2,numpy as np
S='sortie/essais/'
M=cv2.imread(S+'maitre.png').astype(np.float32)
# 4 cotes ramenes a l'orientation 'haut' (exterieur en haut)
H=M[176:270,930:2670];B=M[5316:5410][::-1][:,150:3450];G=M[330:5250,0:92].transpose(1,0,2);D=M[330:5250,3512:3604][:,::-1].transpose(1,0,2)
def periode(b):
    g=b.mean(2);g=g[:len(g)//10*10].reshape(-1,10,g.shape[1]).mean(1);g=g-g.mean(1,keepdims=True);n=g.shape[1]
    def note(p):
        k=int(round(p*8));w=n-k-2;x=np.arange(w)+p*8;x0=x.astype(int);f=(x-x0).astype(np.float32)
        return float((g[:,:w]*(g[:,x0]*(1-f)+g[:,x0+1]*f)).mean())
    P=np.arange(70,78,.1);v=[note(p) for p in P];m=P[int(np.argmax(v))]
    P=np.arange(m-.1,m+.1,.01);v=[note(p) for p in P];return P[int(np.argmax(v))],max(v)/float((g**2).mean())
for n,b in zip('HBGD',(H,B,G,D)):print(n,b.shape,flush=True,*['periode %.2f corr %.2f'%periode(b)])
def tuile(b,p,K=4):
    n=int((b.shape[1]-8)/p)-1;W=int(round(p*K));acc=[]
    for i in range(n):
        m=np.float32([[1/K,0,i*p+2],[0,1/K,0]]);acc.append(cv2.warpAffine(b,m,(W,b.shape[0]*K),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE))
    a=np.stack(acc);return np.clip(np.sort(a,0)[n//4:n-n//4].mean(0),0,255)
T=[]
for b in (H,B,G,D):
    p,_=periode(b);t=tuile(b,p)
    # recentrage par symetrie miroir
    g=t.mean(2);c=[(np.abs(np.roll(g,s,1)-np.roll(g,s,1)[:,::-1]).mean(),s) for s in range(0,t.shape[1],2)];s=min(c)[1];t=np.roll(t,s,1);T.append(np.hstack([t,t]))
h=max(t.shape[0] for t in T);w=max(t.shape[1] for t in T)

U=[]
for t in T:
    u=cv2.resize(t[:,:t.shape[1]//2],(292,376) if t.shape[0]==376 else (292,368),interpolation=cv2.INTER_CUBIC);u=(u+np.roll(u[:,::-1],0,1))/2
    U.append(u)
# phase : la colonnette bleue au centre
for i,u in enumerate(U):
    b=(u[100:150,:,0]-u[100:150,:,2]).mean(0);s=146-int(np.argmax(cv2.GaussianBlur(np.tile(b,3)[None],(0,0),6)[0][292:584]));U[i]=np.roll(u,s,1);U[i]=(U[i]+np.roll(U[i][:,::-1],1,1))/2
np.savez(S+'tuiles.npz',H=U[0],B=U[1],G=U[2],D=U[3])
cv2.imwrite(S+'tuiles.png',np.vstack([np.hstack([cv2.copyMakeBorder(np.hstack([u,u]),0,376-u.shape[0],0,20,cv2.BORDER_CONSTANT,value=(255,255,255)) for u in U[k:k+2]]) for k in (0,2)]).clip(0,255).astype(np.uint8))
# coins
c=[M[176:330,0:154],M[176:330,3450:3604][:,::-1],M[5256:5410,0:154][::-1],M[5256:5410,3450:3604][::-1,::-1]]
cv2.imwrite(S+'coins.png',cv2.resize(np.hstack(c).astype(np.uint8),None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
