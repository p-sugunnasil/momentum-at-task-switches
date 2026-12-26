"""Block-Cayley classifier and exact projection of a carried body direction."""
from __future__ import annotations

import hashlib
import numpy as np

METHODS = ("rsgd", "carry", "reset", "carry-bc", "reset-bc", "projected-bc", "block-adam")
BETA = .9
EYE = np.eye(3)


def transpose(m: np.ndarray) -> np.ndarray:
    return np.swapaxes(m,-1,-2)


def cayley(a: np.ndarray) -> np.ndarray:
    scale = 1. + np.sum(a*a,axis=(1,2))[:,None,None]/8.
    return EYE + (a + .5*(a@a))/scale


def project(g: np.ndarray, memory: np.ndarray) -> tuple[np.ndarray,float]:
    norm_sq = float(np.vdot(g,g))
    correction = max(0., .5 - float(np.vdot(g,memory))/norm_sq) if norm_sq else 0.
    return memory + correction*g, correction


class Adam:
    def __init__(self, shape: tuple[int,...]):
        self.first=np.zeros(shape)
        self.second=np.zeros(shape)

    def direction(self, g: np.ndarray, tick: int) -> np.ndarray:
        self.first=.9*self.first+.1*g
        self.second=.999*self.second+.001*g*g
        return (self.first/(1.-.9**tick))/(np.sqrt(self.second/(1.-.999**tick))+1e-8)


class Learner:
    def __init__(self, features: int, classes: int, seed: int, method: str, rate: float):
        assert features%3==0 and method in METHODS
        self.w=np.tile(EYE,(features//3,1,1))
        self.head=np.random.default_rng(seed).normal(0.,1/np.sqrt(features),(features+1,classes))
        self.head[-1]=0.
        self.method, self.rate=method,rate
        self.m=np.zeros_like(self.w)
        self.head_opt=Adam(self.head.shape)
        self.block_opt=Adam(self.w.shape)
        self.tick=self.age=0
        self.active=0
        self.max_violation=0.
        self.cumulative_violation=0.

    def boundary(self) -> None:
        if self.method in ("reset","reset-bc"):
            self.m.fill(0.)
            self.age=0

    def hidden(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(np.einsum("nbj,bjk->nbk",x,self.w),0.).reshape(len(x),-1)

    def gradients(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
        assert x.ndim==3 and x.shape[1:]==self.w.shape[:2] and len(x)==len(y) and y.min()>=0 and y.max()<self.head.shape[1]
        h=self.hidden(x)
        scores=h@self.head[:-1]+self.head[-1]
        err=np.exp(scores-scores.max(axis=1,keepdims=True))
        err/=err.sum(axis=1,keepdims=True)
        err[np.arange(len(y)),y]-=1.
        err/=len(y)
        deriv=((err@self.head[:-1].T)*(h>0.)).reshape(x.shape)
        return np.einsum("nbj,nbk->bjk",x,deriv), np.vstack([h.T@err,err.sum(axis=0)])

    def update(self, x: np.ndarray,y: np.ndarray) -> None:
        grad, dh=self.gradients(x,y)
        self.tick+=1
        self.age+=1
        self.head-=.01*self.head_opt.direction(dh,self.tick)
        if self.method=="block-adam":
            self.w-=self.rate*self.block_opt.direction(grad,self.tick)
        else:
            v=transpose(self.w)@grad
            g=.5*(v-transpose(v))
            d=g
            if self.method!="rsgd":
                self.m=BETA*self.m+(1.-BETA)*g
                d=self.m
                if self.method.endswith("-bc"):
                    d=d/(1.-BETA**self.age)
                if self.method=="projected-bc":
                    d,alpha=project(g,d)
                    self.active+=int(alpha>0.)
                    violation=float(.5*np.vdot(g,g)-np.vdot(g,d))
                    self.max_violation=max(self.max_violation,violation)
                    self.cumulative_violation+=max(0.,violation)
            self.w=self.w@cayley(-self.rate*d)
        if not np.isfinite(self.w).all() or not np.isfinite(self.head).all():
            raise FloatingPointError("Divergent classifier")

    def score(self, x: np.ndarray,y: np.ndarray, ids: np.ndarray) -> tuple[int,int,float,str]:
        correct=0
        loss=0.
        predhash=hashlib.sha256()
        for start in range(0,len(ids),1024):
            batch=ids[start:start+1024]
            s=self.hidden(x[batch])@self.head[:-1]+self.head[-1]
            s-=s.max(axis=1,keepdims=True)
            pred=s.argmax(axis=1)
            predhash.update(pred.astype("u1").tobytes())
            correct+=int((pred==y[batch]).sum())
            loss+=float((np.log(np.exp(s).sum(axis=1))-s[np.arange(len(batch)),y[batch]]).sum())
        assert len(ids)>0 and 0<=correct<=len(ids)
        return correct,len(ids),loss/len(ids),predhash.hexdigest()


def verify_math() -> None:
    rng=np.random.default_rng(7231)
    a=rng.normal(size=(4,3,3)); a=.2*(a-transpose(a))
    q=cayley(a)
    np.testing.assert_allclose(q,np.linalg.solve(EYE-.5*a,EYE+.5*a),atol=2e-14)
    assert np.max(np.abs(transpose(q)@q-EYE))<2e-14 and np.all(np.linalg.det(q)>0)
    for m in [a,-a,np.zeros_like(a)]:
        d,alpha=project(a,m)
        slack=float(np.vdot(a,d)-.5*np.vdot(a,a))
        assert slack>=-1e-11 and abs(alpha*slack)<1e-10
        np.testing.assert_allclose(d-m,alpha*a,atol=1e-12)
    model=Learner(12,3,17,"rsgd",1.)
    x=rng.normal(size=(19,4,3)); y=rng.integers(0,3,size=19)
    grad,_=model.gradients(x,y)
    derivative=np.vdot(grad,a)
    values=[]
    for sign in [-1.,1.]:
        model.w=cayley(sign*1e-6*a)
        values.append(model.score(x,y,np.arange(len(x)))[2])
    np.testing.assert_allclose((values[1]-values[0])/2e-6,derivative,atol=1e-7)
