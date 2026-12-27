import pickle,numpy as np,cv2;from PIL import Image,ImageDraw,ImageFont
S='sortie/essais/';L=[]
for n,f,js in((50,'b4',(0,1)),(200,'b3',(1,)),(380,'b3',(0,)),(480,'b3',(0,))):
    q=pickle.load(open(S+f'{f}_{n}.pkl','rb'))
    for j in js:
        if j<len(q[1]):L.append((n,q[0][j],q[1][j]))
W=430;H0=300;fo=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',22);fb=ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf',24);im=Image.new('RGB',(4*W+50,90+len(L)*(H0+44)),'white');d=ImageDraw.Draw(im)
for i,(a,b) in enumerate((("L'éditeur",'pixels agrandis'),('Police du Roi Fahd','87,7 / 100'),('Mon ancien tracé','95,4 / 100'),('Nouvelle méthode','97,2 / 100'))):
    d.text((30+i*W,12),a,font=fb,fill=(20,60,120) if i<3 else (0,120,40));d.text((30+i*W,46),b,font=fo,fill=(90,90,90))
for r,(n,s,(y,a,b,m)) in enumerate(L):
    h,w=y.shape;k=min((W-40)/w,H0/h);t=(int(w*k),int(h*k));Y=90+r*(H0+44);d.line((0,Y-6,4*W+50,Y-6),fill=(210,210,210))
    d.text((8,Y),f'p. {n}',font=fo,fill=(150,150,150))
    for i,g in enumerate((255-255*y,255-255*b.astype(np.float32),255-255*a.astype(np.float32),255-255*m.astype(np.float32))):
        z=cv2.resize(g.clip(0,255).astype(np.uint8),t,interpolation=cv2.INTER_NEAREST if i==0 else cv2.INTER_AREA);im.paste(Image.fromarray(z),(30+i*W+(W-40-t[0])//2,Y+20+(H0-t[1])//2))
im.save('comparaison/verdict-methodes.png');print(im.size,len(L))
