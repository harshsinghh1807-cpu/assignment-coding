import math
import torch
def SiLU(x):
    return x*torch.sigmoid(x)
class SwiGLU(torch.nn.Module):
    def __init__(self,d_model,d_ff=None,device=None,dtype=None):
        super().__init__()
        d_ff=64*int((8*d_model/3)/64)
        self.W1=torch.nn.Parameter(torch.empty(d_ff,d_model,device=device,dtype=dtype))
        self.W2=torch.nn.Parameter(torch.empty(d_model,d_ff,device=device,dtype=dtype))
        self.W3=torch.nn.Parameter(torch.empty(d_ff,d_model,device=device,dtype=dtype))
        std=math.sqrt(2/(d_model+d_ff))
        for i in [self.W1,self.W2,self.W3]:
            torch.nn.init.trunc_normal_(i,std=std,a=-3*std,b=3*std)

    def forward(self,x):
        x1=x@self.W1.T
        x2=SiLU(x1)
        x3=x2*(x@self.W3.T)
        x4=x3@self.W2.T
        return x4
