"""Paired-transition CPU spectrum evaluator for the real plasmon Hamiltonian.

All nonzero finite-temperature transitions are retained. The paired algebra
matches the reference response up to floating-point summation order. This class
was validated first in explore/electron_count_spectra.py.
"""
import math
import time
import torch
from forward import interaction_matrices, _fermi_function, eels


class PairedResponse:
    def __init__(self,positions,physical,*,block_size=512,cache_bytes=32*1024**2):
        if type(block_size) is not int or block_size<1:raise ValueError('block_size must be a positive integer')
        if physical['gamma']<=0:raise ValueError('The paired backend requires positive broadening gamma')
        self.physical=dict(physical);self.block_size=block_size
        pos=torch.as_tensor(positions,dtype=torch.float64)
        if pos.ndim!=2 or not bool(torch.isfinite(pos).all()):raise ValueError('Positions must be a finite K by N array')
        with torch.no_grad():
            distances=torch.linalg.vector_norm(pos.T[:,None,:]-pos.T[None,:,:],dim=-1)
            v,h=interaction_matrices(distances,**{k:physical[k] for k in ('q','electron_charge','epsilon_b','u0')})
            self.v=v.to(torch.complex128);self.energies,self.vectors=torch.linalg.eigh(h)
            occupations=_fermi_function(self.energies,physical['fermi_level'],physical['boltzmann_constant'],physical['temperature'])
            ii,jj=torch.triu_indices(pos.shape[1],pos.shape[1],offset=1)
            difference=occupations[ii]-occupations[jj];nonzero=difference!=0
            self.ii,self.jj=ii[nonzero],jj[nonzero]
            self.delta=self.energies[self.ii]-self.energies[self.jj]
            self.numerator=4*difference[nonzero]*self.delta
            self.n=pos.shape[1]
            self.densities=(self.vectors[:,self.ii]*self.vectors[:,self.jj]
                            if self.n*len(self.ii)*8<=cache_bytes else None)
            self.identity=torch.eye(self.n,dtype=torch.complex128)

    def susceptibility(self,frequency):
        if not math.isfinite(frequency) or frequency<0:raise ValueError('Frequency must be finite and nonnegative')
        z=complex(frequency,self.physical['gamma'])
        weights=self.numerator/(self.delta.to(torch.complex128).square()-z*z)
        real=torch.zeros((self.n,self.n),dtype=torch.float64);imag=torch.zeros_like(real)
        step=len(self.ii) if self.densities is not None else self.block_size
        for start in range(0,len(self.ii),max(1,step)):
            stop=start+max(1,step)
            q=(self.densities[:,start:stop] if self.densities is not None else
               self.vectors[:,self.ii[start:stop]]*self.vectors[:,self.jj[start:stop]])
            real.addmm_(q*weights.real[start:stop],q.T)
            imag.addmm_(q*weights.imag[start:stop],q.T)
        return torch.complex(real,imag)

    def first_eels(self,frequency):
        with torch.no_grad():
            started=time.perf_counter();chi=self.susceptibility(float(frequency));response_seconds=time.perf_counter()-started
            started=time.perf_counter()
            eigenvalues=torch.linalg.eigvals(self.identity-self.v@chi)
            value=float(eels(eigenvalues).max())
            dielectric_seconds=time.perf_counter()-started
        if not math.isfinite(value):raise ValueError('Nonfinite FirstEELS')
        return value,response_seconds,dielectric_seconds

