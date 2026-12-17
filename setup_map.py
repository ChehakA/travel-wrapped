"""One-time setup: downloads map data, builds the globe texture, compiles globe.c."""
import json,os,io,tarfile,subprocess,urllib.request,cv2,numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)));os.makedirs('build/map',exist_ok=True)
NE='https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/'
def get(u): return urllib.request.urlopen(u,timeout=120).read()
for n in ('ne_10m_land','ne_10m_lakes','ne_50m_admin_1_states_provinces_lines','ne_50m_admin_0_boundary_lines_land'):
    if not os.path.exists(f'build/map/{n}.json'): print('download',n);d=get(NE+n+'.geojson');open(f'build/map/{n}.json','wb').write(d)
if not os.path.exists('build/map/earth-night.jpg'):
    print('download earth images')
    z=tarfile.open(fileobj=io.BytesIO(get('https://registry.npmjs.org/three-globe/-/three-globe-2.45.7.tgz')))
    for n in ('earth-blue-marble.jpg','earth-night.jpg'): open('build/map/'+n,'wb').write(z.extractfile('package/example/img/'+n).read())
subprocess.check_call('gcc -O3 -march=native -ffast-math -shared -fPIC -o build/globe.so globe.c -lm'.split())
W,H=16384,8192
def rings(g):
    t,c=g['type'],g['coordinates']
    if t=='Polygon': return [c]
    if t=='MultiPolygon': return c
    if t=='LineString': return [[c]]
    if t=='MultiLineString': return [[x] for x in c]
def px(r):
    a=np.array([p[:2] for p in r],float)
    return np.stack([(a[:,0]+180)/360*W*16,(90-a[:,1])/180*H*16],1).round().astype(np.int32)
def feats(f): return [p for x in json.load(open('build/map/'+f+'.json'))['features'] if x['geometry'] for p in rings(x['geometry'])]
land=np.zeros((H,W),np.uint8); coast=np.zeros((H,W),np.uint8); bord=np.zeros((H,W),np.uint8)
for p in feats('ne_10m_land'):
    q=[px(r) for r in p]; cv2.fillPoly(land,q,255,cv2.LINE_AA,4); cv2.polylines(coast,q,True,255,1,cv2.LINE_AA,4)
for p in feats('ne_10m_lakes'):
    q=[px(r) for r in p]; cv2.fillPoly(land,q,0,cv2.LINE_AA,4)
    if np.ptp(q[0],0).max()>16*25: cv2.polylines(coast,q,True,255,1,cv2.LINE_AA,4)
for f,v in(('ne_50m_admin_1_states_provinces_lines',120),('ne_50m_admin_0_boundary_lines_land',220)):
    for p in feats(f): cv2.polylines(bord,[px(r) for r in p],False,v,2,cv2.LINE_AA,4)
I='build/map/'
bm=cv2.cvtColor(cv2.imread(I+'earth-blue-marble.jpg'),cv2.COLOR_BGR2GRAY)
ng=cv2.cvtColor(cv2.imread(I+'earth-night.jpg'),cv2.COLOR_BGR2GRAY)
out=np.empty((H,W,3),np.uint8); S=512
bm=cv2.resize(bm,(W,H),interpolation=cv2.INTER_CUBIC); ng=cv2.resize(ng,(W,H),interpolation=cv2.INTER_CUBIC)
for y in range(0,H,S):
    s=slice(y,y+S); m=land[s,:,None]/np.float32(255); b=bm[s,:,None]/np.float32(255); n=ng[s,:,None]/np.float32(255)
    L=np.float32([40,38,31])*(.62+1.15*b); O=np.float32([50,30,15])*(.85+.9*b)
    c=O*(1-m)+L*m
    c+=np.clip(n-.22,0,1)*m*np.float32([95,165,215])
    c+=bord[s,:,None]/255.*np.float32([26,24,20])+coast[s,:,None]/255.*np.float32([52,44,30])
    out[s]=np.clip(c,0,255)
for k in range(5):
    np.save(f'build/t{k}.npy',out)
    out=cv2.resize(out,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
