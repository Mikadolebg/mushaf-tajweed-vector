import cv2,numpy as np,json,sys,time,torch,torch.nn.functional as F
S='sortie/essais/';G=1.775;R=8;W=272;dev='cuda' if torch.cuda.is_available() else 'cpu';torch.manual_seed(0)
TT=lambda a:torch.frombuffer(bytearray(np.ascontiguousarray(a,np.float32).tobytes()),dtype=torch.float32).reshape(a.shape).to(dev)
NN=lambda t:np.array(t.detach().cpu().tolist(),np.float32)
Hc=46;Hh=Hc*R
D=[]
def periode(z):
    s=z[8:38].transpose(1,0,2).reshape(z.shape[1],-1);n=len(s);X_=np.arange(n)
    def cout(p,ks):
        e=0
        for k in ks:
            x=np.arange(0,int(n-k*p-2));i=x+k*p;a=np.floor(i).astype(int);f=(i-a)[:,None].astype(np.float32);e+=np.abs(s[a]*(1-f)+s[a+1]*f-s[:len(x)]).mean()
        return e
    p=min(np.arange(30,38,.1),key=lambda q:cout(q,(1,2,3)));
    for ks,w,st in(((5,6),.3,.02),((12,13,14),.06,.005),((25,26,27),.02,.001)):p=min(np.arange(p-w,p+w,st),key=lambda q:cout(q,ks))
    return float(p)
for k in range(6):
    im=((cv2.imread(S+f'fam{k}.png')[:,:,::-1].astype(np.float32)/255)**G);x0,x1,y0,y1=json.load(open(S+f'fam{k}.json'))['boite'];px={34.128:0}.get(0);p=34.128 if k in(0,1,4,5) else 34.0;q=33.775
    B={'haut':im[y0-4:y0-4+Hc,x0:x1+1],'bas':im[y1+4:y1+4-Hc:-1,x0:x1+1],'gauche':im[y0:y1+1,x0-4:x0-4+Hc].transpose(1,0,2),'droite':im[y0:y1+1,x1+4:x1+4-Hc:-1].transpose(1,0,2)}
    for c,z in B.items():
        L=z.shape[1];a,b=60,L-60
        if c=='haut':a,b=460,L-460
        per=periode(z[:,a:b])
        D.append(dict(nom=f'{k}{c}',z=TT(z[:,a:b]).permute(2,0,1),a=a,p=per,axe=0 if c in('haut','bas') else 1))
# origine approchée : motif moyen replié (34 colonnes), corrélé en 2-D avec celui de la première bande
def plier(d):
    z=NN(d['z']);l=z.shape[2];c=np.arange(l)+d['a']+.5;u=(c/d['p'])%1*34;h=np.zeros((3,z.shape[1],34));n=np.zeros(34);k=np.floor(u).astype(int)%34
    for a in range(l):h[:,:,k[a]]+=z[:,:,a]
    np.add.at(n,k,1);return h/np.maximum(n,1)
r=plier(D[1])
for d in D:
    h=plier(d);e=[(np.abs(np.roll(h,(-t,s),(2,1))-r)[:,6:36].sum(),t,s) for t in range(34) for s in(-1,0,1)];_,t_,s_=min(e);d['x0'],d['y0']=t_/34*d['p'],-float(s_)
    print(d['nom'],round(d['p'],3),'phase',t_,'cote',s_,round(min(e)[0]/r[:,6:36].size,3),end=' | ')
print()
if len(sys.argv)>2:D=[d for d in D if d['nom'][1:]==sys.argv[2]]
X=torch.full((3,Hh,W),.6,device=dev,requires_grad=True);x0=torch.tensor([d['x0'] for d in D],device=dev,requires_grad=True);y0=torch.tensor([d['y0'] for d in D],device=dev,requires_grad=True);dp=torch.zeros(len(D),device=dev,requires_grad=True)
opt=torch.optim.Adam([{'params':[X],'lr':.03},{'params':[x0,y0],'lr':.02},{'params':[dp],'lr':2e-5}]);t0=time.time();N=int(sys.argv[1])
def rendu(i,Xb):
    d=D[i];h,l=d['z'].shape[1:];c=torch.arange(l,device=dev)+d['a']+.5;u=((c-x0[i])/(d['p']+dp[i]))%1;v=(torch.arange(h,device=dev)+.5-y0[i])/Hc
    gx=((u*W+W)/(3*W))*2-1;gy=v*2-1;return F.grid_sample(Xb,torch.stack([gx[None].expand(h,l),gy[:,None].expand(h,l)],-1)[None],mode='bilinear',padding_mode='border',align_corners=False)[0],u
for it in range(N):
    Xc=X.clamp(0,1);T=torch.cat([Xc,Xc,Xc],2)[None];Xb=F.avg_pool2d(F.pad(T,(R//2,R//2,R//2,R//2),mode='replicate'),R+0,1);Xb=(F.pad(Xb,(0,0,0,0)))[:,:,:Hh,:3*W];Xb=F.interpolate(Xb,size=(Hh,3*W),mode='bilinear') if Xb.shape[-1]!=3*W else Xb
    perte=0
    for i in range(len(D)):
        r,u=rendu(i,Xb);m=((u*34>.8)&(u*34<33.2)).float() if it>N//3 else 1.;perte=perte+((r-D[i]['z']).abs()*m).mean()
    tv=(Xc[:,1:]-Xc[:,:-1]).abs().mean()+(Xc[:,:,1:]-Xc[:,:,:-1]).abs().mean();(perte/len(D)+.004*tv*2).backward();opt.step();opt.zero_grad()
    if it%100==99:print(it+1,'ecart moyen',round(float(perte)/len(D),4),'tv',round(float(tv),4),round(time.time()-t0),'s',flush=True)
for i,d in enumerate(D[:8]):print(d['nom'],'x0',round(float(x0[i]),3),'y0',round(float(y0[i]),3),'p',round(d['p']+float(dp[i]),4))
Xc=NN(X.clamp(0,1));sfx=sys.argv[2] if len(sys.argv)>2 else '';np.save(S+f'tuile{sfx}.npy',Xc);json.dump([dict(nom=d['nom'],x0=float(x0[i]),y0=float(y0[i]),p=d['p']+float(dp[i]),a=d['a']) for i,d in enumerate(D)],open(S+f'tuile{sfx}.json','w'));im=(255*Xc.transpose(1,2,0)**(1/G)).round().astype(np.uint8)[:,:,::-1];cv2.imwrite(S+f'tuile{sfx}.png',cv2.resize(np.hstack([im,im]),None,fx=2.5,fy=2.5,interpolation=cv2.INTER_NEAREST))
