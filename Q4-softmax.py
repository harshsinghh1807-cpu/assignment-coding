import torch
def softmax(x, i):
    max_1= torch.max(x,dim=i,keepdim=True).values
    x=x-max_1
    a=torch.exp(x)
    sum_1=torch.sum(a,dim=i,keepdim=True)
    return a/sum_1
