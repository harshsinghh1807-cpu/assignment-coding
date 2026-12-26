import torch
class RMSNorm(torch.nn.Module):
    def __init__(self,d_model:int,eps:float=1e-5, device=None,dtype=None):
        super().__init__()
        self.eps=eps
        self.gain =torch.nn.Parameter(torch.ones(d_model,device=device,dtype=dtype))

    def forward(self,x:torch.Tensor)->torch.Tensor:
        old_type=x.dtype
        x=x.float()
        x_1=x.pow(2).mean(dim=-1,keepdim=True)
        x=x*torch.rsqrt(x_1+self.eps)
        output=self.gain*x
        return output.to(old_type)
