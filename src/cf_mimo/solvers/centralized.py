"""Centralized user-centric P-MMSE and support-masked global RZF.

P-MMSE uses the overlapping-user set of Björnson & Sanguinetti (22)-(24).
H is already noise-normalized. Estimated channels are treated as observations
without extra knowledge of estimation-error covariance.
"""
import torch


def partial_directions(h, s, p, limit=8):
    b,m,n,k = h.shape
    width = min(m,limit)
    # Pad every local problem to width*N, using zero channels on padded APs.
    valid,idx = s.transpose(1,2).topk(width,dim=-1)
    valid = valid.bool()
    batch = torch.arange(b,device=h.device)[:,None,None]
    local = h[batch,idx] * valid[...,None,None]
    overlap = ((s[batch,idx] > .5) & valid[...,None]).any(2)
    x = local.reshape(b,k,width*n,k) * overlap[...,None,:]
    own = x.diagonal(dim1=1,dim2=3).transpose(1,2)
    reg = torch.eye(width*n,dtype=h.dtype,device=h.device) / p
    u = torch.linalg.solve(x @ x.mH + reg,own.unsqueeze(-1)).reshape(b,k,width,n)
    d = h.new_zeros(b,k,m,n)
    d.scatter_(2,idx.unsqueeze(-1).expand_as(u),u*valid.unsqueeze(-1))
    return d.permute(0,2,3,1)


def global_directions(h, s, p):
    b,m,n,k = h.shape
    x = h.reshape(b,m*n,k)
    eye = torch.eye(k,dtype=h.dtype,device=h.device)
    # Push-through identity, K x K system instead of MN x MN.
    u = torch.linalg.solve(x.mH@x + eye/p,x.mH).mH
    return u.reshape(b,m,n,k)*s.unsqueeze(2)


def allocate(d, weights, pmax, policy):
    if policy not in ("equal","weighted"):
        raise ValueError(policy)
    k = d.size(-1)
    q = torch.ones_like(weights) if policy=="equal" else weights
    q = d.size(1)*pmax*q/q.sum(-1,keepdim=True).clamp_min(1e-30)
    norm = d.abs().square().sum((1,2)).clamp_min(1e-30)
    v = d * (q/norm).sqrt()[:,None,None,:]
    scale = (pmax/v.abs().square().sum((2,3)).clamp_min(1e-30)).sqrt().clamp_max(1.)
    return v*scale[:,:,None,None]


def centralized(h,s,alpha,pmax,kind="pmmse",policy="weighted",limit=8):
    p = h.size(1)*pmax/h.size(-1)
    if kind=="pmmse":
        d = partial_directions(h,s,p,limit)
    elif kind=="rzf":
        d = global_directions(h,s,p)
    else:
        raise ValueError(kind)
    return allocate(d,alpha,pmax,policy)
