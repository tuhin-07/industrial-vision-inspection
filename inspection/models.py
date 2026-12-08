"""CPU inspection bundles. Fit on train/good and calibrate on validation/good."""
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from .data import digest, read, save

def source_hash():
    files = sorted(Path(__file__).parent.glob('*.py'))
    return digest(b''.join(f.name.encode()+f.read_bytes() for f in files))

def frame(path, size):
    with Image.open(path) as im:
        if abs(im.width/im.height-size[0]/size[1]) > .03:
            raise ValueError("Unexpected input aspect ratio")
        return np.asarray(im.convert('L').resize(tuple(size), Image.Resampling.LANCZOS))

def aligned(img, ref, backend):
    if backend=='opencv':
        import cv2
        (dx,dy), _ = cv2.phaseCorrelate(img.astype('float32'),ref.astype('float32'))
        dx,dy = round(dx),round(dy)
    else:
        cross = np.fft.fft2(ref)*np.fft.fft2(img).conj()
        corr = np.fft.ifft2(cross/np.maximum(abs(cross),1e-8)).real
        dy,dx = np.unravel_index(corr.argmax(), img.shape)
        dy,dx = (int(v if v<n//2 else v-n) for v,n in zip((dy,dx),img.shape))
    # Limit correction to small fixture/camera movements. Replicate border pixels.
    dx,dy = (int(np.clip(v,-4,4)) for v in (dx,dy))
    y = np.clip(np.arange(img.shape[0])-dy,0,img.shape[0]-1)
    x = np.clip(np.arange(img.shape[1])-dx,0,img.shape[1]-1)
    return img[np.ix_(y,x)], dx,dy

def patch_modules(weights=None):
    import torch
    from torch import nn
    class Block(nn.Module):
        def __init__(self, inc, out, stride):
            super().__init__()
            self.conv1=nn.Conv2d(inc,out,3,stride,1,bias=False)
            self.bn1=nn.BatchNorm2d(out)
            self.conv2=nn.Conv2d(out,out,3,1,1,bias=False)
            self.bn2=nn.BatchNorm2d(out)
            self.downsample=(nn.Sequential(nn.Conv2d(inc,out,1,stride,bias=False),nn.BatchNorm2d(out))
                             if inc!=out else nn.Identity())
        def forward(self,x):
            y=self.bn1(self.conv1(x)).relu()
            return (self.bn2(self.conv2(y))+self.downsample(x)).relu()
    with torch.random.fork_rng():
        torch.manual_seed(193)
        net=nn.ModuleDict(dict(conv1=nn.Conv2d(3,64,7,2,3,bias=False),bn1=nn.BatchNorm2d(64),
            layer1=nn.Sequential(Block(64,64,1),Block(64,64,1)),
            layer2=nn.Sequential(Block(64,128,2),Block(128,128,1)),
            layer3=nn.Sequential(Block(128,256,2),Block(256,256,1))))
    if weights is not None:
        selected = {k: weights[k] for k in net.state_dict() if k in weights}
        net.load_state_dict(selected)
    return net.eval()

def features(img, net):
    import torch
    import torch.nn.functional as F
    with torch.inference_mode():
        x=torch.from_numpy(img.copy()).float()[None,None]/255.
        x=(x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
        x=F.max_pool2d(net['bn1'](net['conv1'](x)).relu(),3,2,1)
        low=net['layer2'](net['layer1'](x))
        high=net['layer3'](low)
        a=F.avg_pool2d(low,3,1,1)
        b=F.interpolate(F.avg_pool2d(high,3,1,1),size=a.shape[-2:],mode='bilinear',align_corners=False)
        return torch.cat([a,b],1)[0].permute(1,2,0).contiguous()

def coreset(candidates):
    import torch
    points=torch.cat(candidates)
    gen=torch.Generator().manual_seed(31)
    points=points[torch.randperm(len(points),generator=gen)[:8192]]
    projected=points @ torch.randn(points.shape[1],32,generator=gen)
    ix=0
    chosen=[]
    distances=torch.full((len(points),),float('inf'))
    for _ in range(min(512,len(points))):
        chosen.append(ix)
        distances=torch.minimum(distances,(projected-projected[ix]).square().sum(1))
        distances[chosen]=-1
        ix=int(distances.argmax())
    return points[chosen].contiguous()

class Detector:
    def __init__(self,meta,ref=None,net=None,bank=None):
        self.meta,self.ref,self.net,self.bank=meta,ref,net,bank

    def score(self,img):
        if self.ref is not None:
            reg,dx,dy=aligned(img,self.ref,self.meta['backend'])
            diff=reg.astype('float32')-self.ref
            padded=np.pad(abs(diff-np.median(diff)),1,mode='edge')
            windows=np.lib.stride_tricks.sliding_window_view(padded,(3,3))
            heat=windows.mean(axis=(-1,-2))
            # Return evidence in original image coordinates.
            y=np.clip(np.arange(img.shape[0])+dy,0,img.shape[0]-1)
            x=np.clip(np.arange(img.shape[1])+dx,0,img.shape[1]-1)
            heat=heat[np.ix_(y,x)]
        else:
            import torch
            f=features(img,self.net)
            distances=[torch.cdist(part,self.bank).amin(1) for part in f.flatten(0,1).split(512)]
            grid=torch.cat(distances).reshape(f.shape[:2]).numpy()
            heat=np.asarray(Image.fromarray(grid).resize(tuple(self.meta['size']),Image.Resampling.BILINEAR))
        return float(np.quantile(heat,.999)),heat

def route(score, thresholds):
    low,high=thresholds
    return 'priority review' if score>high else 'review' if score>low else 'pass'

def train(home, manifest, method, weights=None):
    root=Path(manifest['root'])
    for row in manifest['items']:
        if row['split'] in ('train','validation') and digest((root/row['path']).read_bytes())!=row['sha']:
            raise ValueError(f"Training or calibration image changed: {row['id']}")
    training=[root/r['path'] for r in manifest['items'] if r['split']=='train']
    validation=[root/r['path'] for r in manifest['items'] if r['split']=='validation']
    with Image.open(training[0]) as im:
        scale=min(1,384/max(im.size))
        size=[max(1,round(v*scale)) for v in im.size]
    meta=dict(method=method,size=size,manifest=manifest['hash'],kind=manifest['kind'],
              code=source_hash(),engine=digest(Path(__file__).read_bytes()),calibration_n=len(validation),score_quantile=.999)
    bundles=home/'bundles'
    bundles.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(dir=bundles))
    try:
        if method=='baseline':
            try:
                import cv2
                meta['backend']='opencv'
            except ImportError:
                meta['backend']='numpy'
            first=frame(training[0],size)
            stack=[aligned(frame(p,size),first,meta['backend'])[0] for p in training]
            ref=np.median(stack,axis=0).astype('float32')
            np.save(tmp/'model.npy',ref)
            model=Detector(meta,ref=ref)
        else:
            import torch
            torch.set_num_threads(2)
            state=None
            if weights:
                if not digest(Path(weights).read_bytes()).startswith('f37072fd'):
                    raise ValueError("Expected official resnet18-f37072fd.pth")
                state=torch.load(weights,map_location='cpu',weights_only=True)
            elif manifest['kind']!='synthetic':
                raise ValueError("Real PatchCore training requires --weights resnet18-f37072fd.pth")
            meta['encoder']='ImageNet ResNet-18' if state else 'seeded untrained ResNet-18 (fixture only)'
            net=patch_modules(state)
            rng=np.random.default_rng(193)
            samples=[]
            for p in training:
                patches=features(frame(p,size),net).flatten(0,1)
                count=min(len(patches),max(1,8192//len(training)))
                samples.append(patches[rng.choice(len(patches),count,replace=False)])
            bank=coreset(samples)
            torch.save(dict(net=net.state_dict(),bank=bank),tmp/'model.pt')
            model=Detector(meta,net=net,bank=bank)
        scores=[model.score(frame(p,size))[0] for p in validation]
        meta['thresholds']=np.quantile(scores,[.97,.99]).tolist()
        meta['artifact']=next(tmp.iterdir()).name
        meta['artifact_sha']=digest((tmp/meta['artifact']).read_bytes())
        key=bundle_id(meta)
        save(tmp/'bundle.json',meta)
        dest=bundles/key
        try:
            tmp.rename(dest)
        except OSError:
            if not dest.is_dir(): raise
            load(home,key)
        return key
    finally:
        if tmp.exists(): shutil.rmtree(tmp)

def bundle_id(meta):
    return meta['method']+'-'+digest(json.dumps(meta,sort_keys=True).encode())[:16]

def load(home,key):
    if Path(key).name!=key: raise ValueError("Invalid bundle name")
    folder=home/'bundles'/key
    meta=read(folder/'bundle.json')
    if bundle_id(meta)!=key: raise ValueError("Bundle metadata checksum mismatch")
    if meta.get('engine') != digest(Path(__file__).read_bytes()):
        raise ValueError('This bundle requires its original scoring code. Retrain it or restore its engine revision.')
    p=folder/meta['artifact']
    if digest(p.read_bytes())!=meta['artifact_sha']: raise ValueError("Bundle artifact checksum mismatch")
    if meta['method']=='baseline': return Detector(meta,ref=np.load(p,allow_pickle=False))
    import torch
    torch.set_num_threads(2)
    state=torch.load(p,map_location='cpu',weights_only=True)
    return Detector(meta,net=patch_modules(state['net']),bank=state['bank'])
