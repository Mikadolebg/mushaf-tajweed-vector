import json,sys,cv2,numpy as np
S='sortie/essais/';D=sys.argv[1]
L=[]
for n in range(3,605):
    b=json.load(open(D+f'/page{n:03d}.json',encoding='utf-8'))
    if 'superposition' not in b or 'amas' not in b['superposition']:continue
    m=json.load(open(f'cache-authentique/m{n:03d}.json'))['m'];im=None
    for x,y,l,h,k,e in b['superposition']['amas']['decor']:
        t=abs(k*e)
        if t<30 or min(l,h)<=1 and max(l,h)>=10:continue
        if im is None:im=cv2.imread(f'cache-authentique/a{n:03d}.png').astype(int)
        z=im[max(y-4,0):y+h+4,max(x-4,0):x+l+4];c=z.max(2)-z.min(2)
        if (c>40).mean()>.03 or (z.min(2)>250).mean()<.25:continue
        L.append((round(t),n,round((x-m[0][2])/m[0][0]),round((y-m[1][2])/m[1][1]),x,y,l,h,k,e))
L.sort(reverse=True);json.dump(L,open(S+'titres.json','w'));print(len(L));print(*L[:int(sys.argv[2])],sep='\n')
