"""familles de décor : pages dont le cadre et la légende sont identiques au pixel (à une translation entière près)"""
import cv2,numpy as np,json,sys
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
def une(n):
    a=cv2.imread(f'cache-authentique/a{n:03d}.png');b=(np.abs(a[::5].astype(int)-(250,184,5)).max(2)<70);c=np.flatnonzero(b.mean(0)>.25);b=(np.abs(a[:,::5].astype(int)-(250,184,5)).max(2)<70);l=np.flatnonzero(b.mean(1)>.25)
    if not len(c) or not len(l):return n,None,None
    x0,x1,y0,y1=int(c[0]),int(c[-1]),int(l[0]),int(l[-1]);g=a[y1+12:y1+150,x0:x1+1];h=a[y1-34:y1+1,x0:x1+1]
    return n,(x0,x1,y0,y1),np.vstack([g,h]).astype(np.int16)
with ThreadPoolExecutor(6) as ex:R=list(ex.map(une,range(3,605)))
F=[]
for n,b,z in R:
    if z is None:print('page sans cadre',n);continue
    for f in F:
        if f['z'].shape==z.shape and np.abs(f['z']-z).mean()<1.2:f['p'].append((n,b));break
    else:F.append(dict(z=z,p=[(n,b)]))
for f in sorted(F,key=lambda f:-len(f['p'])):
    pos=sorted({b for _,b in f['p']});print(len(f['p']),'pages',f['z'].shape,'positions',pos[:6],'ex.',[n for n,_ in f['p']][:8],'parité',{n%2 for n,_ in f['p']})
json.dump([f['p'] for f in F],open(S:='sortie/essais/familles.json','w'))
