"""Bords des alifs, rangée par rangée : courbe continue ou escalier d'un scan ?"""
import sys,cv2,numpy as np
F=[];P=[];A=[]
for n in map(int,sys.argv[1:]):
    g=cv2.imread(f'cache-authentique/a{n:03d}.png').min(2).astype(np.float32);y=(255-g)/255;b=(y>.5).astype(np.uint8);k,lab,st,_=cv2.connectedComponentsWithStats(b[250:2700,150:1900],connectivity=8)
    for i in range(1,k):
        x,v,w,h,a=st[i]
        if not(h>=34 and w<=.45*h and a/(w*h)>.3 and w<24):continue
        z=y[250+v:250+v+h,150+x-3:150+x+w+3].copy();m=cv2.dilate((lab[v:v+h,max(0,x-3):x+w+3]==i).astype(np.uint8),np.ones((3,3),np.uint8))
        if m.shape!=z.shape:continue
        z=np.where(m>0,z,0)
        r=np.arange(5,h-5);pic=z[r].max(1)
        if (pic<.985).any():continue
        c=z[r].argmax(1);L=np.array([q for q in range(len(r))]);g0=np.array([j-z[q,:j].sum() for q,j in zip(r,c)]);d0=np.array([j+z[q,j:].sum() for q,j in zip(r,c)])
        for e in(g0,d0):
            t=np.linspace(-1,1,len(e));p=np.polyfit(t,e,5);res=e-np.polyval(p,t)
            if np.abs(res).max()>.6 or len(e)<24:continue
            pe=np.abs(np.polyval(np.polyder(p),t)).mean()*2/len(e);A.append((res.std(),pe));F+=list(np.mod(e,1));w_=np.hanning(len(res));P.append(np.interp(np.linspace(0,.5,40),np.fft.rfftfreq(len(res)),np.abs(np.fft.rfft(res*w_))**2/len(res)))
A=np.array(A);F=np.array(F);print(len(A),'bords d alif ; écart à une courbe lisse : médiane',A[:,0].__array__().__class__ and round(float(np.median(A[:,0])),3),'px')
h,_=np.histogram(F,20,(0,1));print('position du bord dans le pixel (20 cases, 100 = uniforme) :',(h/h.mean()*100).round().astype(int).tolist())
for q in(2,3,4):
    h,_=np.histogram(np.mod(F*q,1),8,(0,1));print(f'grille {300*q} ppp :',(h/h.mean()*100).round().astype(int).tolist())
s=np.mean(P,0);print('énergie du tremblé par période (px) :',[(round(1/f,1),round(float(v*1e4),1)) for f,v in zip(np.linspace(0,.5,40)[3::4],s[3::4])])
