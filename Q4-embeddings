import torch
class Embedding(torch.nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        W=torch.empty(num_embeddings,embedding_dim,device=device,dtype=dtype)
        self.W=torch.nn.Parameter(W)
        torch.nn.init.trunc_normal_(self.W,mean=0,std=1,a=-3,b=3)

    def forward(self, token_ids):
        output=self.W[token_ids]
        return output
