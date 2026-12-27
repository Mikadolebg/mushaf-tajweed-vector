import cv2,numpy as np,json,sys,time,torch,torch.nn.functional as F
S='sortie/essais/';G=1.775;dev='cuda';R=4;L0,H0=1472.,173.5;W,H=int((L0+4)*R),int((H0+4.5)*R);torch.manual_seed(0)
TT=lambda a:torch.frombuffer(bytearray(np.ascontiguousarray(a,np.float32).tobytes()),dtype=torch.float32).reshape(a.shape).to(dev)
def NN(t):t=t.detach().cpu().contiguous();return np.array(t.flatten().tolist(),np.float32).reshape(tuple(t.shape))
B=json.load(open(S+'bandeaux.json'));B=B[::max(1,len(B)//56)];D=[]
for n,x0,y0,x1,y1 in B:
    a=cv2.imread(f'cache-authentique/a{n:03d}.png')[:,:,::-1];i,j=int(x0)-1,int(y0)-1;z=a[j:int(y1)+3,i:int(x1)+3];D.append((TT((z.astype(np.float32)/255)**G).permute(2,0,1),i,j,x0,y0,x1,y1))
PAL=TT(np.array([(0,0,0),(0,150,63),(195,161,54),(255,255,255)],np.float32)/255)**G
X=torch.full((3,H,W),.5,device=dev,requires_grad=True);dx=torch.zeros(len(D),2,device=dev,requires_grad=True);opt=torch.optim.Adam([{'params':[X],'lr':.04},{'params':[dx],'lr':.003}]);N=int(sys.argv[1]);t0=time.time()
for it in range(N):
    Xc=X.clamp(0,1);Xb=F.interpolate(F.avg_pool2d(F.pad(Xc[None],(2,2,2,2),mode='replicate'),R,1),size=(H,W),mode='bilinear');perte=0;K=np.random.default_rng(it).choice(len(D),16,replace=False)
    for k in K:
        z,i,j,x0,y0,x1,y1=D[k];h,l=z.shape[1:];s=(torch.arange(l,device=dev)+.5+i-x0-dx[k,0])*L0/(x1-x0)+2;t=(torch.arange(h,device=dev)+.5+j-y0-dx[k,1])*H0/(y1-y0)+2
        r=F.grid_sample(Xb,torch.stack([(s*R/W*2-1)[None].expand(h,l),(t*R/H*2-1)[:,None].expand(h,l)],-1)[None],mode='bilinear',padding_mode='border',align_corners=False)[0];perte=perte+(r-z).abs().mean()
    tv=torch.sqrt((Xc[:,1:,:-1]-Xc[:,:-1,:-1])**2+(Xc[:,:-1,1:]-Xc[:,:-1,:-1])**2+1e-4).sum(0).mean();w=max(0,(it-N*.4)/(N*.6))*.03;pal=(Xc[None]-PAL[:,:,None,None]).abs().sum(1).min(0)[0].mean();(perte/16+.006*tv+w*pal).backward();opt.step();opt.zero_grad()
    if it%100==99:print(it+1,'ecart',round(float(perte)/16,4),'tv',round(float(tv),4),'pal',round(float(pal),4),round(time.time()-t0),'s',flush=True)
e=(X.clamp(0,1)[None]-PAL[:,:,None,None]).abs().sum(1).argmin(0);e=NN(e.float()).astype(np.uint8);np.savez_compressed(S+'bandeau_final.npz',e=e,taille=np.array([L0,H0]),marge=2,R=R);c=(NN(PAL)**(1/G)*255).round().astype(np.uint8);im=c[e][:,:,::-1];cv2.imwrite(S+'ba.png',np.vstack([im[:,:1900],im[:,-1900:]]));print('decalages max',NN(dx.abs().max(0)[0]))
