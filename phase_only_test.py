import numpy as np

def losses_pop(Thetas,X,y,H,C):
    # Thetas [Ppop,P], X [B,n] in [-1,1]
    B,n=X.shape; pop=Thetas.shape[0]
    Phi=Thetas[:,:n*H].reshape(pop,n,H)
    Psi=Thetas[:,n*H:].reshape(pop,H,C)
    inp=np.exp(1j*np.pi*(X+1)/2) # B,n unit waves
    conn=np.exp(1j*Phi) # pop,n,H
    z=np.einsum('bn,pnh->pbh',inp,conn)
    a=np.abs(z)/np.sqrt(n)
    w=np.einsum('pbh,phc->pbc',a,np.exp(1j*Psi))
    logits=np.abs(w)**2/H
    Y=np.eye(C)[y][None,:,:]
    loss=np.mean((logits-Y)**2,axis=(1,2))
    acc=np.mean(np.argmax(logits,axis=2)==y[None,:],axis=1)
    return loss,acc

def train(X,y,H,C=2,seed=0,iters=300,pop=160,sigma=.12,lr=.06):
    rng=np.random.default_rng(seed); P=X.shape[1]*H+H*C
    th=rng.normal(0,.7,P); m=np.zeros(P); v=np.zeros(P); best=(9,0,th.copy())
    for t in range(1,iters+1):
        eps=rng.normal(size=(pop//2,P)); eps=np.vstack([eps,-eps])
        losses,_=losses_pop(th+sigma*eps,X,y,H,C)
        ranks=np.argsort(np.argsort(losses)); fit=-(ranks/(pop-1)-.5)
        grad=(eps*fit[:,None]).mean(0)/sigma
        m=.9*m+.1*grad; v=.999*v+.001*grad**2
        th += lr*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
        if t%10==0:
            l,a=losses_pop(th[None],X,y,H,C)
            if l[0]<best[0]: best=(l[0],a[0],th.copy())
    return best

def parity(n):
    X=np.array([[int(b) for b in format(i,f'0{n}b')] for i in range(2**n)],float)*2-1
    return np.c_[X,np.ones(len(X))],(X>0).sum(1)%2

def moons(n=600,seed=1):
    rng=np.random.default_rng(seed); t=rng.uniform(0,np.pi,n//2)
    x1=np.c_[np.cos(t),np.sin(t)]; t=rng.uniform(0,np.pi,n//2)
    x2=np.c_[1-np.cos(t),.5-np.sin(t)]
    X=np.vstack([x1,x2])+rng.normal(0,.08,(n,2)); y=np.r_[np.zeros(n//2,int),np.ones(n//2,int)]
    X=np.clip((X-X.mean(0))/(X.std(0)*1.5),-1,1); X=np.c_[X,np.ones(n)]; idx=rng.permutation(n)
    return X[idx],y[idx]

for n,H in [(4,8),(5,12),(6,16)]:
    X,y=parity(n); res=[train(X,y,H,seed=s,iters=250) for s in range(5)]
    print(f'parity{n} params={X.shape[1]*H+H*2} accs={[round(r[1],3) for r in res]}')
X,y=moons(); Xtr,ytr,Xte,yte=X[:400],y[:400],X[400:],y[400:]
for s in range(5):
    l,a,th=train(Xtr,ytr,16,seed=s,iters=200,pop=128)
    lt,at=losses_pop(th[None],Xte,yte,16,2)
    print('moons',s,'train',round(a,3),'test',round(at[0],3))
