import numpy as np, time, json

rng_global = np.random.default_rng(0)
data = np.load('/home/hatch/workspace/wave-neural-network/data/mnist.npz')
Xtr, ytr, Xte, yte = data['x_train'], data['y_train'], data['x_test'], data['y_test']
# Use 20k train for a fast first test, full 10k test.
idx = rng_global.permutation(len(Xtr))[:20000]
Xtr, ytr = Xtr[idx], ytr[idx]
Xtr = Xtr.reshape(len(Xtr), -1).astype(np.float32) / 127.5 - 1.0
Xte = Xte.reshape(len(Xte), -1).astype(np.float32) / 127.5 - 1.0
H = 32
EPOCHS = 25
BATCH = 128

class Adam:
    def __init__(self, params, lr=0.003):
        self.p = params; self.m = [np.zeros_like(x) for x in params]; self.v = [np.zeros_like(x) for x in params]
        self.lr = lr; self.t = 0
    def step(self, grads):
        self.t += 1
        for i, g in enumerate(grads):
            self.m[i] = 0.9*self.m[i] + 0.1*g
            self.v[i] = 0.999*self.v[i] + 0.001*g*g
            mh = self.m[i]/(1-0.9**self.t); vh = self.v[i]/(1-0.999**self.t)
            self.p[i] -= self.lr*mh/(np.sqrt(vh)+1e-8)

def softmax_ce(logits, y):
    z = logits - logits.max(1, keepdims=True); e = np.exp(z); p = e/e.sum(1, keepdims=True)
    loss = -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
    d = p.copy(); d[np.arange(len(y)), y] -= 1; d /= len(y)
    acc = np.mean(np.argmax(logits, 1) == y)
    return loss, acc, d

def batches(seed):
    rng = np.random.default_rng(seed); order = rng.permutation(len(Xtr))
    for i in range(0, len(order), BATCH):
        j = order[i:i+BATCH]; yield Xtr[j], ytr[j]

# ---------- Phase-only wave network ----------
# Input pixel x in [-1,1] -> unit wave phase pi*(x+1)/2, plus constant reference wave.
# Hidden: interference sum, activation = magnitude. Output: interference sum, logit = energy.
# Only phase offsets Phi/Psi are learned. Gradient training is used here only to test capacity.
def phase_forward(params, X):
    Phi, Psi = params
    theta = np.pi*(X+1)/2
    ct, st = np.cos(theta), np.sin(theta)
    ct = np.c_[ct, np.ones(len(X), dtype=np.float32)]; st = np.c_[st, np.zeros(len(X), dtype=np.float32)]
    cp, sp = np.cos(Phi), np.sin(Phi)
    zr = ct@cp - st@sp; zi = ct@sp + st@cp
    n = Phi.shape[0]; mag = np.sqrt(zr*zr + zi*zi) + 1e-8; a = mag/np.sqrt(n)
    cq, sq = np.cos(Psi), np.sin(Psi)
    wr = a@cq; wi = a@sq; logits = (wr*wr + wi*wi)/H
    cache = (ct, st, cp, sp, zr, zi, mag, a, cq, sq, wr, wi)
    return logits, cache

def phase_backward(params, cache, dlogits):
    Phi, Psi = params; ct, st, cp, sp, zr, zi, mag, a, cq, sq, wr, wi = cache
    dwr = 2*wr/H*dlogits; dwi = 2*wi/H*dlogits
    dPsi = a.T@(-sq*dwr + cq*dwi) if False else (a[:,:,None]*(-sq[None,:,:]*dwr[:,None,:] + cq[None,:,:]*dwi[:,None,:])).sum(0)
    da = dwr@cq.T + dwi@sq.T
    n = Phi.shape[0]
    dzr = da*zr/(mag*np.sqrt(n)); dzi = da*zi/(mag*np.sqrt(n))
    # dPhi_ji = sum_b [-(st_bj*cp_ji+ct_bj*sp_ji)*dzr_bi + (ct_bj*cp_ji-st_bj*sp_ji)*dzi_bi]
    dPhi = -(st.T@dzr)*cp - (ct.T@dzr)*sp + (ct.T@dzi)*cp - (st.T@dzi)*sp
    return [dPhi, dPsi]

def train_phase(seed=0, epochs=EPOCHS):
    rng = np.random.default_rng(seed)
    params = [rng.normal(0, 0.7, (785, H)).astype(np.float32), rng.normal(0, 0.7, (H, 10)).astype(np.float32)]
    opt = Adam(params, lr=0.01)
    for ep in range(epochs):
        for X, y in batches(seed*1000+ep):
            logits, cache = phase_forward(params, X); loss, acc, d = softmax_ce(logits, y)
            opt.step(phase_backward(params, cache, d))
    return params

def eval_phase(params):
    accs = []
    for i in range(0, len(Xte), 1000):
        logits, _ = phase_forward(params, Xte[i:i+1000]); accs.append(np.argmax(logits,1)==yte[i:i+1000])
    return float(np.mean(np.concatenate(accs)))

# ---------- Standard MLP, same hidden width ----------
def train_mlp(seed=0, epochs=EPOCHS):
    rng = np.random.default_rng(seed)
    params = [rng.normal(0, np.sqrt(2/784), (784,H)).astype(np.float32), np.zeros(H,np.float32),
              rng.normal(0, np.sqrt(2/H), (H,10)).astype(np.float32), np.zeros(10,np.float32)]
    opt = Adam(params, lr=0.003)
    for ep in range(epochs):
        for X,y in batches(seed*1000+ep):
            W1,b1,W2,b2 = params; hpre = X@W1+b1; h = np.maximum(hpre,0); logits = h@W2+b2
            loss,acc,d = softmax_ce(logits,y)
            dW2 = h.T@d; db2 = d.sum(0); dh = (d@W2.T)*(hpre>0); dW1 = X.T@dh; db1 = dh.sum(0)
            opt.step([dW1,db1,dW2,db2])
    return params

def eval_mlp(params):
    W1,b1,W2,b2 = params; ok=[]
    for i in range(0,len(Xte),1000):
        h=np.maximum(Xte[i:i+1000]@W1+b1,0); ok.append(np.argmax(h@W2+b2,1)==yte[i:i+1000])
    return float(np.mean(np.concatenate(ok)))

# ---------- AdderNet-style L1 network ----------
# Hidden response = -mean_j |x_j-F_ji|; output = -mean_i |a_i-G_ik|. No multiplications in forward layers.
def adder_forward(params,X):
    F,G = params
    # chunk over hidden units to limit memory
    a = np.empty((len(X),H),np.float32)
    for i in range(H):
        a[:,i] = -np.mean(np.abs(X-F[:,i][None,:]),axis=1)
    logits = np.empty((len(X),10),np.float32)
    for k in range(10):
        logits[:,k] = -np.mean(np.abs(a-G[:,k][None,:]),axis=1)*10.0
    return logits,a

def train_adder(seed=0,epochs=EPOCHS):
    rng=np.random.default_rng(seed)
    params=[rng.normal(0,0.5,(784,H)).astype(np.float32), rng.normal(-0.5,0.2,(H,10)).astype(np.float32)]
    opt=Adam(params,lr=0.01)
    for ep in range(epochs):
        for X,y in batches(seed*1000+ep):
            F,G=params; logits,a=adder_forward(params,X); loss,acc,d=softmax_ce(logits,y)
            # logits_k=-10/H sum_i |a_i-G_ik|
            dG=np.empty_like(G); da=np.zeros_like(a)
            for k in range(10):
                s=np.sign(a-G[:,k][None,:])
                dG[:,k]=10.0/H*(d[:,k][:,None]*s).sum(0)
                da += -10.0/H*d[:,k][:,None]*s
            dF=np.empty_like(F)
            for i in range(H):
                s=np.sign(X-F[:,i][None,:])
                dF[:,i]=1.0/784*(da[:,i][:,None]*s).sum(0)
            opt.step([dF,dG])
    return params

def eval_adder(params):
    ok=[]
    for i in range(0,len(Xte),1000):
        logits,_=adder_forward(params,Xte[i:i+1000]); ok.append(np.argmax(logits,1)==yte[i:i+1000])
    return float(np.mean(np.concatenate(ok)))

results={}
for name,train,ev in [('phase',train_phase,eval_phase),('mlp',train_mlp,eval_mlp),('adder',train_adder,eval_adder)]:
    t0=time.time(); params=train(seed=0); acc=ev(params); dt=time.time()-t0
    npar=sum(p.size for p in params)
    results[name]={'test_acc':acc,'params':int(npar),'train_seconds':round(dt,1)}
    print(name,results[name],flush=True)
    if name=='phase':
        # hardware-ish robustness: phase quantization and phase noise
        for levels in [4,8,16,32]:
            step=2*np.pi/levels
            q=[np.round(p/step)*step for p in params]
            print(' phase quant',levels,round(eval_phase(q),4),flush=True)
            results[f'phase_quant_{levels}']=eval_phase(q)
        rng=np.random.default_rng(42)
        for sigma in [0.05,0.1,0.2]:
            accs=[eval_phase([p+rng.normal(0,sigma,p.shape).astype(np.float32) for p in params]) for _ in range(3)]
            print(' phase noise',sigma,[round(a,4) for a in accs],flush=True)
            results[f'phase_noise_{sigma}']=accs
print(json.dumps(results,indent=2))
with open('/home/hatch/workspace/wave-neural-network/mnist_results.json','w') as f: json.dump(results,f,indent=2)
