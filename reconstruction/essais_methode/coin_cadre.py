"""coin du cadre à 8 points par px : 4 coins x 6 familles, du filet extérieur à la première couture"""
import cv2,numpy as np,json,sys,time,torch,torch.nn.functional as F
S='sortie/essais/';G=1.775;dev='cuda';C=43;N_=C*8;torch.manual_seed(0)
TT=lambda a:torch.frombuffer(bytearray(np.ascontiguousarray(a,np.float32).tobytes()),dtype=torch.float32).reshape(a.shape).to(dev)
NN=lambda t:np.array(t.detach().cpu().tolist(),np.float32)
Z=np.load(S+'tuile_finale.npz');P={n:(float(a),float(b),float(p)) for n,a,b,p in zip(Z['nom'],Z['x0'],Z['y0'],Z['p'])};PAL=TT(Z['pal'])
VERT=np.array((0,.39,.084));CREME=np.array((1,.97,.78));BLANC=np.ones(3);D=[];BORDS={}
def bord(v,fond):           # bord extérieur du filet vert, compté depuis l'extérieur
    t=((v-VERT)@(fond-VERT))/((fond-VERT)@(fond-VERT));i=int(np.argmax(t<.02));return i-1+float(np.clip(t[i-1],0,1))
for k in range(6):
    a=((cv2.imread(S+f'fam{k}.png')[:,:,::-1].astype(np.float32)/255)**G);x0,x1,y0,y1=json.load(open(S+f'fam{k}.json'))['boite'];m=lambda z,ax:np.median(z,ax)
    fg=m(a[1000:1033,x0-9:x0+2],0);fd=m(a[1000:1033,x1+9:x1-2:-1],0);fh=m(a[y0-9:y0+2,1000:1033],1);fb=m(a[y1+9:y1-2:-1,1000:1033],1)
    e=[bord(v,CREME if v[0][2]<.9 else BLANC) for v in(fg,fd,fh,fb)];X0,X1,Y0,Y1=x0-9+e[0],x1+10-e[1],y0-9+e[2],y1+10-e[3];BORDS[k]=(X0,Y0,X1,Y1)
    # premières coutures
    def premiere(nom,origine,bord,sens,L=0):
        x,_,p=P[f'{k}{nom}'];c=origine+x
        if sens>0:return c+p*np.ceil((bord+20-c)/p)
        return c+p*np.floor((bord-20-c)/p)
    G_,D_,H_,B_=[premiere('bas',x0,X0,1),premiere('bas',x0,X1,-1),premiere('gauche',y0,Y0,1),premiere('gauche',y0,Y1,-1)];print(k,'bords',[round(v,2) for v in BORDS[k]],'coutures',[round(v,2) for v in(G_-X0,X1-D_,H_-Y0,Y1-B_)],'tuiles',round((D_-G_)/P[f'{k}bas'][2],3),round((B_-H_)/P[f'{k}gauche'][2],3))
    for cx,sx,wx in((X0,1,G_-X0),(X1,-1,X1-D_)):
        for cy,sy,wy in((Y0,1,H_-Y0),(Y1,-1,Y1-B_)):
            i0=int(np.floor(min(cx,cx+sx*C)))-1;j0=int(np.floor(min(cy,cy+sy*C)))-1;z=a[j0:j0+C+3,i0:i0+C+3];D.append(dict(z=TT(z).permute(2,0,1),i0=i0,j0=j0,cx=cx,cy=cy,sx=sx,sy=sy,wx=wx,wy=wy))
json.dump({k:list(map(float,v)) for k,v in BORDS.items()},open(S+'bords.json','w'));N=int(sys.argv[1])
X=torch.full((3,N_,N_),.5,device=dev,requires_grad=True);dx=torch.zeros(len(D),device=dev,requires_grad=True);dy=torch.zeros(len(D),device=dev,requires_grad=True);opt=torch.optim.Adam([{'params':[X],'lr':.03},{'params':[dx,dy],'lr':.003}]);W0=np.mean([d['wx'] for d in D]);H0=np.mean([d['wy'] for d in D]);t0=time.time()
for it in range(N):
    Xc=X.clamp(0,1);Xb=F.interpolate(F.avg_pool2d(F.pad(Xc[None],(4,4,4,4),mode='replicate'),8,1),size=(N_,N_),mode='bilinear');perte=0
    for n,d in enumerate(D):
        h,l=d['z'].shape[1:];s=(torch.arange(l,device=dev)+.5+d['i0']-d['cx']-dx[n])*d['sx']*W0/d['wx'];t=(torch.arange(h,device=dev)+.5+d['j0']-d['cy']-dy[n])*d['sy']*H0/d['wy']
        r=F.grid_sample(Xb,torch.stack([(s/C*2-1)[None].expand(h,l),(t/C*2-1)[:,None].expand(h,l)],-1)[None],mode='bilinear',padding_mode='border',align_corners=False)[0];m=((s>2.4)&(s<W0-.8))[None]&((t>2.4)&(t<H0-.8))[:,None]&~((s>33.4)[None]&(t>33.4)[:,None]);perte=perte+((r-d['z']).abs()*m).mean()
    tv=torch.sqrt((Xc[:,1:,:-1]-Xc[:,:-1,:-1])**2+(Xc[:,:-1,1:]-Xc[:,:-1,:-1])**2+1e-4).sum(0).mean();w=max(0,(it-N*.4)/(N*.6))*.02;pal=((Xc[None]-PAL[[0,1,2,3,5]][:,:,None,None]).abs().sum(1).min(0)[0]).mean();(perte/len(D)+.010*tv+w*pal).backward();opt.step();opt.zero_grad()
    if it%300==299:print(it+1,'ecart',round(float(perte)/len(D),4),'tv',round(float(tv),4),'pal',round(float(pal),4),round(time.time()-t0),'s',flush=True)
z=NN(X.clamp(0,1));p=NN(PAL);e=np.array([0,1,2,3,5])[np.abs(z[None]-p[[0,1,2,3,5]][:,:,None,None]).sum(1).argmin(0)].astype(np.uint8);np.savez(S+'coin_final.npz',x=z,e=e,W=W0,H=H0);c=(255*p.clip(0,1)**(1/G)).round().astype(np.uint8);cv2.imwrite(S+'coin_f.png',cv2.resize(np.hstack([(255*z.transpose(1,2,0)**(1/G)).round().astype(np.uint8),c[e]])[:,:,::-1],None,fx=2.6,fy=2.6,interpolation=cv2.INTER_NEAREST))
