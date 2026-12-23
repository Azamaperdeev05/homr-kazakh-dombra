"""Compare homr, v7 and v8 on 37 real pages without a gold (modal_compare.py --mode real): share of bars that fill their meter.
A bar can fill its meter and still have wrong notes, so this is only a hint. Run: python3 compare_real.py"""
import os,glob,random
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import score_kuis as s
V=tuple(v for v in ("homr_flags","v7","v8","v13") if os.path.isdir(f"pred/real_{v}"))
names=sorted(set.intersection(*[{os.path.basename(p)[:-9] for p in glob.glob(f'pred/real_{v}/*.musicxml')} for v in V]))
def run(b):
    """longest run of identical onsets/pitches: a sign of a decoder loop"""
    best=cur=0;last=None
    for bar in b:
        d={}
        for (o,m,u),n in bar['notes'].items(): d.setdefault(o,[]).append(m)
        for o in sorted(d):
            k=tuple(sorted(d[o]));cur=cur+1 if k==last else 1;last=k;best=max(best,cur)
    return best
R={v:{} for v in V}
for v in V:
    for n in names:
        b=s.read_bars(f'pred/real_{v}/{n}.musicxml');R[v][n]=b
print(len(names),'pages')
tot={v:[(sum(bool(x['notes']) and x['fits'] for x in R[v][n]),len(R[v][n]),sum(sum(x['notes'].values()) for x in R[v][n])) for n in names] for v in V}
for v in V:
    f=sum(a for a,_,_ in tot[v]);t=sum(b for _,b,_ in tot[v]);print(v,'bars',t,'bars that fill the meter',f,'%.1f%%'%(100*f/t),'notes',sum(c for *_,c in tot[v]),'long repeats>=24:',sum(run(R[v][n])>=24 for n in names))
def boot(a,b):
    rng=random.Random(0);d=[(y[0]-x[0]) for x,y in zip(tot[a],tot[b])];B=[max(x[1],y[1]) for x,y in zip(tot[a],tot[b])];o=[]
    for _ in range(10000):
        ix=[rng.randrange(len(d)) for _ in d];o.append(100*sum(d[i] for i in ix)/sum(B[i] for i in ix))
    o.sort();return '%+.1f [%.1f; %.1f]'%(100*sum(d)/sum(B),o[250],o[9750]),'pages better/worse',sum(x>0 for x in d),sum(x<0 for x in d)
for x,y in (('homr_flags','v7'),('homr_flags','v8'),('v7','v8'),('homr_flags','v13'),('v7','v13'),('v8','v13')):
    if x in V and y in V: print(f'{y} - {x}',boot(x,y))
big=sorted(names,key=lambda n:-abs(tot['v8'][names.index(n)][0]-tot['v7'][names.index(n)][0]))
for n in big[:12]:
    i=names.index(n);print(n,{v:tot[v][i][:2] for v in V})
# where v7 and v8 read the same bar differently: whose version fits
c={'both fit':0,'only v8 fits':0,'only v7 fits':0,'none':0};same=0;L=[]
for n in names:
    for i,j in s.align(R['v7'][n],R['v8'][n]):
        if i is None or j is None: continue
        a,b=R['v7'][n][i],R['v8'][n][j]
        if a['notes']==b['notes']: same+=1;continue
        k='both fit' if a['fits'] and b['fits'] else 'only v8 fits' if b['fits'] else 'only v7 fits' if a['fits'] else 'none';c[k]+=1
        if k=='both fit': L.append((n,i+1,j+1))
print('same bar',same,'different',c);print(len(L),L[:40])
