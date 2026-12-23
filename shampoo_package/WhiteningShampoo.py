import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "shampoo_package"))

import torch
from torch.optim import Optimizer
#from ShampooExperiment.Grafting import AdagradGraft
from Grafting import AdagradGraft
#from ShampooExperiment.CustomShampoo import CustomShampoo

"""Whitening Shampoo
ref: https://en.wikipedia.org/wiki/Whitening_transformation, https://arxiv.org/pdf/2509.22938, https://arxiv.org/pdf/1512.00809
"""
class WhiteningShampoo(Optimizer):
    def __init__(self, groups, lr, debug=False, beta2=.85, **kwargs):
        data=dict(lr=lr)
        super().__init__(groups, data)
        self.device=groups[0].device
        self.state={} #paramteter state dictionary
        self.cache={}
        for g in self.param_groups:
            for p in g['params']:
                self.state[p]={} #init each parameter's state
                self.state[p]['graft']=AdagradGraft(None, p) #init Adagrad grafting
                self.state[p]['L']=torch.eye(p.shape[0],device=self.device) #p's left preconditioner
                self.state[p]['R']=torch.eye(p.shape[1],device=self.device) #p's right preconditioner
                self.cache[p]={}
                self.cache[p]['Lp']=torch.eye(p.shape[0],device=self.device)
                self.cache[p]['Rp']=torch.eye(p.shape[1],device=self.device)
        self.debug=debug
        self.iter=0
        self.beta2=beta2 #for L, R exp. decay (.85)
        self.fails=0

    def step(self):
        for g in self.param_groups:
            for p in g['params']:
                graft=self.state[p]['graft']
                grad=p.grad

                self.state[p]['L'].lerp_(grad@grad.T,1-self.beta2)
                self.state[p]['R'].lerp_(grad.T@grad,1-self.beta2)
                L=self.state[p]['L']
                R=self.state[p]['R']
                #Cholesky of original Sigma
                Lp=torch.linalg.cholesky_ex(.001*torch.eye(L.shape[0],device=self.device)+L)
                Rp=torch.linalg.cholesky_ex(.001*torch.eye(R.shape[0],device=self.device)+R)
                if Lp.info!=0 or Rp.info!=0:
                    #print("failed 1st Cholesky")
                    self.fails+=1
                    update=grad
                    break
                Lp=Lp.L
                Rp=Rp.L

                Lp=torch.linalg.inv_ex(.001*torch.eye(L.shape[0],device=self.device)+Lp)
                assert Lp.info==0, "failed Lp inverse"
                #get inverse kronecker factor for inverse Sigma
                Lp=Lp.inverse.T@Lp.inverse

                Rp=torch.linalg.inv_ex(.001*torch.eye(R.shape[0],device=self.device)+Rp)
                assert Rp.info==0, "failed Rp inverse"
                #get inverse kronecker factor for inverse Sigma
                Rp=Rp.inverse.T@Rp.inverse

                #cholesky_factor=L of inverse Sigma and set W=L.T
                Lp=torch.linalg.cholesky_ex(.001*torch.eye(L.shape[0],device=self.device)+Lp)
                Rp=torch.linalg.cholesky_ex(.001*torch.eye(R.shape[0],device=self.device)+Rp)
                if Lp.info!=0 or Rp.info!=0:
                    #print("failed 2nd Cholesky")
                    self.fails+=1
                    update=grad
                else:
                    update=Lp.L@grad@Rp.L.T/torch.trace(Lp.L)

                #grafting, update
                graft.add_statistics(grad) #update grafting state
                graft_grad=graft.precondition_gradient(grad) #do grafting
                graft_n=torch.linalg.norm(graft_grad, ord='fro')
                shampoo_n=torch.linalg.norm(update, ord='fro')
                p.data-=g['lr']*(graft_n/(shampoo_n+1e-8))*update #param update with grafting
        self.iter+=1

    def zero_grad(self, set_to_none = True):
        super().zero_grad(set_to_none)
