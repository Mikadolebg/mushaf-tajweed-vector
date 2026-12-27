"""tuile finale : 24 bandes, couture à u=0, couleurs ramenées à la palette"""
import cv2,numpy as np,json,sys,time,torch,torch.nn.functional as F
S='sortie/essais/';G=1.775;R=8;W=272;Hc=46;Hh=Hc*R;dev='cuda';torch.manual_seed(0)
TT=lambda a:torch.frombuffer(bytearray(np.ascontiguousarray(a,np.float32).tobytes()),dtype=torch.float32).reshape(a.shape).to(dev)
NN=lambda t:np.array(t.detach().cpu().tolist(),np.float32)
J={};D=[]
for c in('haut','bas','gauche','droite'):
    for d in json.load(open(S+f'tuile{c}.json')):J[d['nom']]=d
ref={}
for k in range(6):
    im=((cv2.imread(S+f'fam{k}.png')[:,:,::-1].astype(np.float32)/255)**G);x0,x1,y0,y1=json.load(open(S+f'fam{k}.json'))['boite']
    B={'haut':im[y0-4:y0-4+Hc,x0:x1+1],'bas':im[y1+4:y1+4-Hc:-1,x0:x1+1],'gauche':im[y0:y1+1,x0-4:x0-4+Hc].transpose(1,0,2),'droite':im[y0:y1+1,x1+4:x1+4-Hc:-1].transpose(1,0,2)}
    for c,z in B.items():
        L=z.shape[1];a,b=(460,L-460) if c=='haut' else (60,L-60);j=J[f'{k}{c}'];D.append(dict(nom=j['nom'],z=TT(z[:,a:b]).permute(2,0,1),a=a,p=j['p'],x0=j['x0'],y0=j['y0']))
# position de la couture dans chaque tuile d'orientation : colonne la plus pâle du fond bleu, au-dessus du motif
for c in('haut','bas','gauche','droite'):
    X=np.load(S+f'tuile{c}.npy');s=X[0,44:320].mean(0)*0+X[:,44:60].mean((0,1));z=np.convolve(np.r_[X[0]][:,:][40:52].mean(0),[1,1,1],'same');u=int(np.argmax(z));ref[c]=u
print('couture',ref)
for d in D:d['x0']+=ref[d['nom'][1:]]/W*d['p']
PAL=TT(np.array([(0,.5234,.8716),(.6613,.399,.0001),(1,1,1),(.8,.013,.013),(0,.39,.084),(0,.21,.36)],np.float32))
X=torch.full((3,Hh,W),.5,device=dev,requires_grad=True);x0=torch.tensor([d['x0'] for d in D],device=dev,requires_grad=True);y0=torch.tensor([d['y0'] for d in D],device=dev,requires_grad=True)
opt=torch.optim.Adam([{'params':[X],'lr':.03},{'params':[x0,y0],'lr':.004}]);t0=time.time();N=int(sys.argv[1])
def rendu(i,Xb):
    d=D[i];h,l=d['z'].shape[1:];c=torch.arange(l,device=dev)+d['a']+.5;u=((c-x0[i])/d['p'])%1;v=(torch.arange(h,device=dev)+.5-y0[i])/Hc
    return F.grid_sample(Xb,torch.stack([(((u*W+W)/(3*W))*2-1)[None].expand(h,l),(v*2-1)[:,None].expand(h,l)],-1)[None],mode='bilinear',padding_mode='border',align_corners=False)[0],u
for it in range(N):
    Xc=X.clamp(0,1);T=torch.cat([Xc,Xc,Xc],2)[None];Xb=F.interpolate(F.avg_pool2d(F.pad(T,(4,4,4,4),mode='replicate'),R,1),size=(Hh,3*W),mode='bilinear');perte=0
    for i in range(len(D)):
        r,u=rendu(i,Xb);m=((u*33>.8)&(u*33<32.2)).float();perte=perte+(((r-D[i]['z']).abs()*m)[:,5:41]).mean()
    tv=torch.sqrt((Xc[:,1:,:-1]-Xc[:,:-1,:-1])**2+(Xc[:,:-1,1:]-Xc[:,:-1,:-1])**2+1e-4).sum(0).mean();w=max(0,(it-N*.4)/(N*.6))*.02
    pal=((Xc[None]-PAL[[0,1,2,3,5]][:,:,None,None]).abs().sum(1).min(0)[0]).mean();(perte/len(D)+.006*tv+w*pal).backward();opt.step();opt.zero_grad()
    if it%200==199:print(it+1,'ecart',round(float(perte)/len(D),4),'tv',round(float(tv),4),'pal',round(float(pal),4),round(time.time()-t0),'s',flush=True)
    if it==int(N*.38):
        z=NN(X.clamp(0,1));m=(z[2]<.62)&(z[0]<.12)&(z[1]<.35);
        if m.sum()>50:print('ombre',np.median(z[:,m],1),m.sum());PAL[5]=TT(np.median(z[:,m],1))
        m=(z[0]>.6)&(z[1]<.12);print('rouge',np.median(z[:,m],1),m.sum());PAL[3]=TT(np.median(z[:,m],1))
z=NN(X.clamp(0,1));e=np.array([0,1,2,3,5])[np.abs(z[None]-NN(PAL)[[0,1,2,3,5]][:,:,None,None]).sum(1).argmin(0)].astype(np.uint8);np.savez(S+'tuile_finale.npz',x=z,e=e,pal=NN(PAL),x0=NN(x0),y0=NN(y0),p=np.array([d['p'] for d in D]),nom=np.array([d['nom'] for d in D]))
c=(255*NN(PAL).clip(0,1)**(1/G)).round().astype(np.uint8);print('palette',c.tolist());im=np.hstack([(255*z.transpose(1,2,0)**(1/G)).round().astype(np.uint8),c[e]])[:,:,::-1];cv2.imwrite(S+'tuile_f.png',cv2.resize(im,None,fx=3,fy=3,interpolation=cv2.INTER_NEAREST))
for i,d in enumerate(D):print(d['nom'],round(float(x0[i])%d['p'],3),round(float(y0[i]),3),round(d['p'],4),end=' | ')
