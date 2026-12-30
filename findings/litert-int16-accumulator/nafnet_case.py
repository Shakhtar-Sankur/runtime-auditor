"""Real models and real photos that pass 2^31 in an int16 global average.

NAFNet (photo restoration, megvii-research/NAFNet, MIT; the published GoPro-width32 and SIDD-width32 weights) averages every feature map over the whole image.
Only those averages are done in int16 here; the rest of the network stays in float32, so any change comes from them.
Usage: python nafnet_case.py NAFNet-GoPro-width32.pth photo.jpg [comparison.png]
Needs: pip install ai-edge-litert numpy flatbuffers torch pillow; about 8 GB of memory and 2 minutes for 6 megapixels."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'auditor'))
import numpy as np, torch, torch.nn as nn
from PIL import Image
from lite import model, run, O, MODES
class LN(nn.Module):
    def __init__(s,c): super().__init__(); s.weight=nn.Parameter(torch.ones(c)); s.bias=nn.Parameter(torch.zeros(c))
    def forward(s,x): m=x.mean(1,keepdim=True); v=(x-m).pow(2).mean(1,keepdim=True); return (x-m)/(v+1e-6).sqrt()*s.weight.view(1,-1,1,1)+s.bias.view(1,-1,1,1)
class SG(nn.Module):
    def forward(s,x): a,b=x.chunk(2,1); return a*b
class Pool(nn.Module):
    fn=None; name=''
    def forward(s,x): return x.mean((2,3),keepdim=True) if s.fn is None else s.fn(s.name,x)
class Block(nn.Module):
    def __init__(s,c):
        super().__init__(); d=2*c
        s.conv1=nn.Conv2d(c,d,1); s.conv2=nn.Conv2d(d,d,3,padding=1,groups=d); s.conv3=nn.Conv2d(d//2,c,1)
        s.sca=nn.Sequential(Pool(),nn.Conv2d(d//2,d//2,1)); s.sg=SG(); s.conv4=nn.Conv2d(c,d,1); s.conv5=nn.Conv2d(d//2,c,1); s.norm1=LN(c); s.norm2=LN(c)
        s.beta=nn.Parameter(torch.zeros(1,c,1,1)); s.gamma=nn.Parameter(torch.zeros(1,c,1,1))
    def forward(s,i): x=s.sg(s.conv2(s.conv1(s.norm1(i)))); x=s.conv3(x*s.sca(x)); y=i+x*s.beta; x=s.conv5(s.sg(s.conv4(s.norm2(y)))); return y+x*s.gamma
class NAFNet(nn.Module):
    def __init__(s,w=32,mid=12,enc=(2,2,4,8),dec=(2,2,2,2)):
        super().__init__(); s.intro=nn.Conv2d(3,w,3,padding=1); s.ending=nn.Conv2d(w,3,3,padding=1); s.encoders=nn.ModuleList(); s.decoders=nn.ModuleList(); s.ups=nn.ModuleList(); s.downs=nn.ModuleList(); c=w
        for n in enc: s.encoders.append(nn.Sequential(*[Block(c) for _ in range(n)])); s.downs.append(nn.Conv2d(c,2*c,2,2)); c*=2
        s.middle_blks=nn.Sequential(*[Block(c) for _ in range(mid)])
        for n in dec: s.ups.append(nn.Sequential(nn.Conv2d(c,2*c,1,bias=False),nn.PixelShuffle(2))); c//=2; s.decoders.append(nn.Sequential(*[Block(c) for _ in range(n)]))
        for k,m in s.named_modules():
            if isinstance(m,Pool): m.name=k
    def forward(s,inp):
        x=s.intro(inp); e=[]
        for a,b in zip(s.encoders,s.downs): x=a(x); e.append(x); x=b(x)
        x=s.middle_blks(x)
        for a,b,k in zip(s.decoders,s.ups,e[::-1]): x=a(b(x)+k)
        return s.ending(x)+inp

def psnr(a, b): return float(10 * torch.log10(1 / ((a.clamp(0, 1) - b.clamp(0, 1)) ** 2).mean()))
def quant(z, k): return torch.stack([torch.round(c / scale[k]).clamp_(-32768, 32767).to(torch.int16) for c in z[0]])
def half_away(t, n): return torch.where(t > 0, (t + n // 2).div(n, rounding_mode='trunc'), (t - n // 2).div(n, rounding_mode='trunc'))
def calibrate(k, z):
    scale[k] = float(z.abs().max()) / 32767; q = quant(z, k); t = q.sum((1, 2), dtype=torch.int64)
    if (t.abs() >= 2**31).any() and not real: real.update(layer=k, q=q, total=t)      # first layer that passes 2^31
    return z.mean((2, 3), keepdim=True)
def int16_mean(wrap):
    def f(k, z):
        n = z.shape[2] * z.shape[3]; t = quant(z, k).sum((1, 2), dtype=torch.int64)
        if wrap: w = (t + 2**31) % 2**32 - 2**31; (hits.append((k, n, int((w != t).sum()), len(t))) if (w != t).any() else None); t = w
        return (half_away(t, n).float() * scale[k]).view(1, -1, 1, 1)
    return f
def litert(real):
    q, t = real['q'], real['total']; c, h, w = q.shape; bad = torch.nonzero(t.abs() >= 2**31).flatten().tolist(); x = q[bad].permute(1, 2, 0).numpy()[None]
    d = dict(t='int16', scale=scale[real['layer']], zp=0); a, b = dict(shape=x.shape, **d), dict(shape=(1, 1, 1, len(bad)), **d)
    ms = {'AVERAGE_POOL_2D': model('AVERAGE_POOL_2D', [a, b], [0], [1], O('Pool2DOptions', padding=1, strideW=1, strideH=1, filterWidth=w, filterHeight=h), version=3),
          'MEAN': model('MEAN', [a, dict(shape=(2,), t='int32', data=np.array([1, 2], np.int32)), b], [0], [2], O('ReducerOptions', keepDims=True), version=2)}
    print(f"released LiteRT kernels on the real activations of {real['layer']} ({h} x {w}), channels {bad}\n  {'correct':28}{half_away(t[bad], h * w).tolist()}")
    for name, m in ms.items():
        for mode in MODES: print(f"  {name + ' ' + mode:28}{run(m, [x], mode).flatten().tolist()}")
if __name__ == '__main__':
    torch.set_num_threads(os.cpu_count()); s = torch.load(sys.argv[1], map_location='cpu', weights_only=True); s = s.get('params', s)
    net = (NAFNet() if 'middle_blks.11.beta' in s else NAFNet(mid=1, enc=(1, 1, 1, 28), dec=(1, 1, 1, 1))).eval(); net.load_state_dict(s)      # SIDD (noise) or GoPro (blur)
    im = np.asarray(Image.open(sys.argv[2]).convert('RGB'), np.float32) / 255; im = im[:im.shape[0] // 16 * 16, :im.shape[1] // 16 * 16]; x = torch.from_numpy(im.transpose(2, 0, 1)[None].copy()); scale, real, hits = {}, {}, []
    with torch.no_grad():
        Pool.fn = staticmethod(calibrate); y = net(x); print(f'{os.path.basename(sys.argv[2])}: {im.shape[0]} x {im.shape[1]}; float output against the input {psnr(y, x):.1f} dB (a sharp photo should come back almost unchanged)')
        if real: litert(real); real.clear()
        Pool.fn = staticmethod(int16_mean(False)); a = net(x); Pool.fn = staticmethod(int16_mean(True)); b = net(x)
    print(f'output against float: int16 averages with an exact total {psnr(a, y):.1f} dB, with an int32 total {psnr(b, y):.1f} dB')
    for k, n, c, m in hits: print(f'  passed 2^31: {k}, {c} of {m} channels, {n} values each')
    if not hits: print('  no total passed 2^31')
    if len(sys.argv) > 3:   # exact total on the left, int32 total on the right
        Image.fromarray((torch.cat([a, b], 3)[0].clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)).resize((1600, 1600 * im.shape[0] // im.shape[1] // 2), Image.LANCZOS).save(sys.argv[3])
