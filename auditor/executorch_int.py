"""ExecuTorch portable kernels against exact Python integers; each operator in its own process because a crash is a possible answer."""
import sys, subprocess, signal
if len(sys.argv) > 1:
    import warnings, logging; warnings.filterwarnings('ignore'); logging.disable(50)
    import torch, math; from executorch.runtime import Runtime; from executorch.exir import to_edge, EdgeCompileConfig
    op, t, edge = sys.argv[1], getattr(torch, sys.argv[2]), sys.argv[3] == 'edge'; i = torch.iinfo(t); g = torch.Generator().manual_seed(0)
    trunc = lambda a,b: abs(a)//abs(b)*(1 if (a<0)==(b<0) else -1)
    B = {'add':(lambda a,b:a+b,torch.add),'sub':(lambda a,b:a-b,torch.sub),'mul':(lambda a,b:a*b,torch.mul),'floor_divide':(lambda a,b:a//b,torch.floor_divide),'div_trunc':(trunc,lambda a,b:torch.div(a,b,rounding_mode='trunc')),'div_floor':(lambda a,b:a//b,lambda a,b:torch.div(a,b,rounding_mode='floor')),
         'remainder':(lambda a,b:a%b,torch.remainder),'fmod':(lambda a,b:a-b*trunc(a,b),torch.fmod),'maximum':(max,torch.maximum),'minimum':(min,torch.minimum),'pow':(lambda a,b:a**b,torch.pow)}
    U = {'sum':(lambda r:sum(r),lambda x:torch.sum(x,1)),'cumsum':(None,lambda x:torch.cumsum(x,1)),'amax':(max,lambda x:torch.amax(x,1)),'amin':(min,lambda x:torch.amin(x,1)),'argmax':(lambda r:r.index(max(r)),lambda x:torch.argmax(x,1)),'prod':(math.prod,lambda x:torch.prod(x,1)),'abs':(None,torch.abs),'neg':(None,torch.neg)}
    class M(torch.nn.Module):
        def __init__(s,f): super().__init__(); s.f = f
        def forward(s,*a): return s.f(*a)
    fit = lambda v,ty: torch.iinfo(ty).min <= v <= torch.iinfo(ty).max
    rnd = lambda sh,lo,hi: torch.randint(max(lo,i.min), min(hi,i.max), sh, generator=g, dtype=t)
    if op in B:
        f,h = B[op]
        if edge: a,b = torch.tensor([i.min]*4,dtype=t),torch.tensor([-1]*4,dtype=t)
        elif op == 'pow': a,b = rnd((4,65),i.min,i.max),torch.randint(0,3,(4,65),generator=g).to(t)
        else: a,b = rnd((4,65),i.min,i.max),rnd((4,65),i.min,i.max); b[:, ::3] = 3; b[:,1::3] = -7 if i.min < 0 else 7; b[b==0]=1; a[0,:5]=i.max
        xs = (a,b); ex = [f(x,y) for x,y in zip(a.flatten().tolist(), b.flatten().tolist())]
    else:
        a = rnd((6,65),i.min,i.max) if op in('amax','amin','argmax','abs','neg') else rnd((6,65),-(i.max//65),i.max//65) if op != 'prod' else torch.randint(1,3,(6,5),generator=g).to(t)*1
        if op == 'prod' and t == torch.int64: a[:,0] = 2**55+1
        xs = (a,); rows = a.tolist(); f,h = U[op]
        ex = [z for r in rows for z in ([sum(r[:k+1]) for k in range(65)] if op=='cumsum' else [abs(v) for v in r] if op=='abs' else [-v for v in r] if op=='neg' else [f(r)])]
    ep = torch.export.export(M(h), xs); m = Runtime.get().load_program(to_edge(ep, compile_config=EdgeCompileConfig(_check_ir_validity=False)).to_executorch().buffer).load_method('forward')
    out = m.execute(xs)[0]; got = out.flatten().tolist(); bad = [(k,e,q) for k,(e,q) in enumerate(zip(ex,got)) if fit(e,out.dtype) and e != q]; n = sum(fit(e,out.dtype) for e in ex)
    print(f'{n} checked, {len(bad)} wrong', str(bad[:2]) if bad else '', out.dtype); sys.exit()
import concurrent.futures as cf
ops = ['add','sub','mul','floor_divide','div_trunc','div_floor','remainder','fmod','maximum','minimum','pow','sum','cumsum','amax','amin','argmax','prod','abs','neg']
jobs = [(o,t,'x') for o in ops for t in ('int8','uint8','int16','int32','int64')] + [(o,t,'edge') for o in ('floor_divide','div_trunc','div_floor','remainder','fmod') for t in ('int8','int32','int64')]
def go(j):
    p = subprocess.run([sys.executable,'-W','ignore',__file__,*j],capture_output=True,text=True)
    return j, p.stdout.strip().split('\n')[-1] if p.returncode == 0 else ('KILLED '+signal.Signals(-p.returncode).name if p.returncode < 0 else 'error '+p.stderr.strip().split('\n')[-1][:140])
n = 0
with cf.ThreadPoolExecutor(4) as ex:
    for j,r in ex.map(go, jobs):
        ok = ', 0 wrong' in r; n += int(r.split()[0]) if 'checked' in r else 0
        if not ok or j[2]=='edge': print(*j, '->', r[:260], flush=True)
print('exact comparisons', n)
