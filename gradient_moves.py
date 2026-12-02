"""Differentiable proxy sensitivities used only to rank feasible grid hops."""
from __future__ import annotations
import math
import time
import numpy as np
import torch
from forward import interaction_matrices, _fermi_function, eels


def hamiltonian(positions,physical):
    positions=torch.as_tensor(positions,dtype=torch.float64)
    distance=torch.linalg.vector_norm(positions.T[:,None,:]-positions.T[None,:,:],dim=-1)
    return interaction_matrices(distance,**{k:physical[k] for k in ('q','electron_charge','epsilon_b','u0')})[1]


def spectrum_from_h(raw_h,frequencies,physical,*,gamma,mode_temperature=.02):
    """Preserve autograd; q=1 couples V directly to the symmetric H.

    All unordered transitions are retained, including exact-zero terms. This
    small-N pilot batches frequencies and is not a large-N gradient backend.
    """
    if physical['q']!=1:raise ValueError('The affine H/V proxy requires q=1')
    if gamma<=0:raise ValueError('Proxy broadening must be positive')
    n=len(raw_h)
    if n>30:raise ValueError('This batched gradient prototype is limited to N<=30')
    h=(raw_h+raw_h.T)/2
    h=h-torch.diag_embed(torch.diagonal(h))
    eigenvalues,vectors=torch.linalg.eigh(h)
    occupations=_fermi_function(eigenvalues,physical['fermi_level'],physical['boltzmann_constant'],physical['temperature'])
    i,j=torch.triu_indices(n,n,offset=1)
    delta=eigenvalues[i]-eigenvalues[j]
    q=vectors[:,i]*vectors[:,j]
    products=(q[:,None,:]*q[None,:,:]).reshape(n*n,-1).T
    omega=torch.as_tensor(frequencies,dtype=torch.float64)
    z=torch.complex(omega,torch.full_like(omega,gamma))
    weights=4*(occupations[i]-occupations[j])*delta/(delta.square()[None,:]-z.square()[:,None])
    chi=torch.complex(weights.real@products,weights.imag@products).reshape(len(omega),n,n)
    identity=torch.eye(n,dtype=torch.float64)
    coulomb=identity*(physical['u0']/physical['epsilon_b'])-h*(physical['electron_charge']**2/(4*math.pi*physical['epsilon_b']))
    dielectric=identity.to(torch.complex128)[None,:,:]-coulomb.to(torch.complex128)[None,:,:]@chi
    losses=eels(torch.linalg.eigvals(dielectric))
    if mode_temperature==0:return losses.amax(dim=-1)
    if mode_temperature<0:raise ValueError('Mode temperature must be nonnegative')
    probability=torch.softmax(losses/mode_temperature,dim=-1)
    return (probability*losses).sum(dim=-1)


def proxy_loss(spectrum,target,*,mass_weight=.1):
    # CDF discrepancy responds to displaced peaks; the mass term retains scale.
    tiny=torch.finfo(torch.float64).eps
    x=spectrum.clamp_min(0);y=target.clamp_min(0)
    mass_x=x.sum().clamp_min(tiny);mass_y=y.sum().clamp_min(tiny)
    cdf_x=x.cumsum(0)/mass_x;cdf_y=y.cumsum(0)/mass_y
    return (cdf_x-cdf_y).square().mean()+mass_weight*torch.log(mass_x/mass_y).square()


class GradientOracle:
    def __init__(self,target_positions,physical,stages,*,mode_temperature=.02,mass_weight=.1):
        self.target_h=hamiltonian(target_positions,physical).detach()
        self.physical=physical;self.stages=stages
        self.mode_temperature=mode_temperature;self.mass_weight=mass_weight;self.targets={}

    def stage(self,fraction):
        return max(i for i,s in enumerate(self.stages) if fraction>=s['fraction'])

    def gradient(self,positions,stage_index):
        clock=time.perf_counter();stage=self.stages[stage_index]
        frequencies=np.linspace(.1,30.,stage['frequency_count'])
        if stage_index not in self.targets:
            with torch.no_grad():self.targets[stage_index]=spectrum_from_h(self.target_h,frequencies,self.physical,
                gamma=stage['gamma'],mode_temperature=self.mode_temperature).detach()
        target_seconds=time.perf_counter()-clock
        h=hamiltonian(positions,self.physical).detach().requires_grad_(True)
        start=time.perf_counter();spectrum=spectrum_from_h(h,frequencies,self.physical,gamma=stage['gamma'],mode_temperature=self.mode_temperature)
        loss=proxy_loss(spectrum,self.targets[stage_index],mass_weight=self.mass_weight)
        forward_seconds=time.perf_counter()-start
        start=time.perf_counter();gradient=torch.autograd.grad(loss,h)[0];backward_seconds=time.perf_counter()-start
        if not bool(torch.isfinite(gradient).all()):raise FloatingPointError('Proxy gradient is nonfinite')
        gradient=(gradient+gradient.T)/2
        self.last_spectrum=spectrum.detach().numpy().copy()
        return gradient.detach().numpy(),{'proxy_loss':float(loss.detach()),'target_proxy_seconds':target_seconds,
            'proxy_forward_seconds':forward_seconds,'proxy_backward_seconds':backward_seconds,
            'total_seconds':time.perf_counter()-clock,'gradient_norm':float(torch.linalg.vector_norm(gradient)),
            'gamma':stage['gamma'],'frequency_count':len(frequencies),'stage':stage_index}


def ranked_hops(codec,sampler,sites,gradient=None):
    """Exact finite H changes for legal hops, with fixed labels before encoding."""
    sites=codec.validate_sites(sites);positions=codec.decode(sites).reshape(codec.problem.n_dimensions,-1)
    index={site:i for i,site in enumerate(sites)};q=codec.problem.physical['q'];rows=[]
    for source,destination in sampler.local_hops(sites):
        i=index[source]
        new=np.array(np.unravel_index(destination,codec.problem.grid_shape),dtype=float)*codec.problem.grid_spacing
        score=0.
        if gradient is not None:
            old_distance=np.linalg.norm(positions[:,i,None]-positions,axis=0)
            new_distance=np.linalg.norm(new[:,None]-positions,axis=0)
            old_distance[i]=new_distance[i]=1.
            change=old_distance**(-q)-new_distance**(-q);change[i]=0
            score=float(2*np.dot(gradient[i],change))
        key=tuple(sorted((set(sites)-{source})|{destination}))
        rows.append({'sites':key,'source':source,'destination':destination,'predicted_change':score})
    if gradient is not None:rows.sort(key=lambda r:(r['predicted_change'],r['source'],r['destination']))
    return rows
