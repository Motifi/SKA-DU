"""Jointly Gaussian estimate, conditional on each channel's actual shadow gain."""
import torch


def estimate(h,beta,eta,innovation):
    """eta scalar or [B,1,1,1]; beta [B,M,K], innovation iid CN(0,1)."""
    return (1-eta)*h+(eta*(1-eta)*beta.unsqueeze(2)).sqrt()*innovation


def moments(h,hat):
    delta=h-hat
    err=delta.abs().square().flatten(1).sum(1)
    signal=h.abs().square().flatten(1).sum(1)
    cross=(hat.conj()*delta).sum()/(hat.norm()*delta.norm())
    return dict(mean_ratio=float((err/signal).mean()),aggregate=float(err.sum()/signal.sum()),
                correlation=float(cross.abs()),corr_real=float(cross.real),corr_imag=float(cross.imag))


def topk_gain(gain,limit,cap):
    mask=torch.zeros_like(gain,dtype=torch.bool)
    mask.scatter_(1,gain.topk(limit,dim=1).indices,True)
    keep=torch.zeros_like(mask)
    keep.scatter_(2,gain.masked_fill(~mask,-1.).topk(cap,dim=2).indices,True)
    return (mask & keep).float()


def slow_weights(beta,n,noise):
    w=1/((beta.sum(1)*n/noise).sqrt()+1e-6)
    return w/w.mean(1,keepdim=True)
