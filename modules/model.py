import torch
import torch.nn as nn


class SparsityModule(nn.Module):
    def __init__(self, k: int=2):
        super(SparsityModule,self).__init__()
        self.k = k

    def forward(self, x: torch.Tensor):
        src = x 
        sparsity = self.get_sparsity(src,self.k)
        diff_x = torch.diff(x)
        diff_x = torch.reshape(diff_x,(-1,diff_x.shape[-1]))
        L1_norms = torch.norm(diff_x,p=1,dim=1)
        _,roi_indices = torch.topk(L1_norms, int(sparsity*x.shape[0]), largest=True)
        return sparsity,roi_indices
    
    def get_sparsity(self, x: torch.Tensor, k: int):
        eps = 1e-8
        data_2d = torch.reshape(x,(-1,x.shape[-1]))
        L1 = torch.norm(data_2d,p=1,dim=1)
        Lk = torch.norm(data_2d,p=k,dim=1)
        sparsity = data_2d.shape[0]**((1-k)/k)*(L1/(Lk+eps))/10
        return torch.mean(sparsity)


class TransformerBranch(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, layers: int, num_heads: int, stride: int):
        super(TransformerBranch, self).__init__()
        self.conv = nn.Conv1d(input_dim, hidden_dim, kernel_size=1, stride=stride)
        scale = hidden_dim ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(hidden_dim))
        self.transf_encoder = Transformer(hidden_dim, layers, num_heads)

    def forward(self, x: torch.Tensor):
        x = self.conv(x)
        x = x.permute(2,0,1)
        class_emb = self.class_embedding.to(x.dtype) + torch.zeros(1, x.shape[1], x.shape[2], device=x.device)
        x = torch.cat([class_emb, x], dim=0)
        x = self.transf_encoder(x)
        x = x.permute(1,2,0)
        return x


class Transformer(nn.Module):
    def __init__(self, hidden_dim: int, layers: int, num_heads: int):
        super(Transformer,self).__init__()
        self.resblocks = nn.Sequential(*[TransformerBlock(hidden_dim, num_heads) for _ in range(layers)])

    def forward(self, x: torch.Tensor):
        return self.resblocks(x)


class TransformerBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int):
        super(TransformerBlock, self).__init__()
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.multi_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=0.1)
        self.mlp = nn.Sequential(
            nn.Conv1d(hidden_dim, 2*hidden_dim, kernel_size=1),
            nn.BatchNorm1d(2*hidden_dim),
            nn.LeakyReLU(),
            nn.Conv1d(2*hidden_dim, hidden_dim, kernel_size=1),
        )
        
    def forward(self, x: torch.Tensor, x_mask: torch.Tensor=None):
        src = x
        x = self.layer_norm(x)
        x2, _ = self.multi_attn(x, x, x, attn_mask=x_mask)
        src = src + x2
        x = self.layer_norm(src)
        x2 = self.mlp(x.permute(1,2,0))
        x = src + x2.permute(2,0,1)
        x = self.layer_norm(x)
        return x


class CNNBranch(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, stride: int):
        super(CNNBranch,self).__init__()
        self.encoder = CnnBlock(input_dim, hidden_dim, stride)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(hidden_dim, input_dim, kernel_size=3, stride=stride),
            nn.Sigmoid(),
        )
        
    def forward(self, x: torch.Tensor):
        en_out = self.encoder(x)
        de_out = self.decoder(en_out)
        return en_out, de_out


class CnnBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int=3):
        super(CnnBlock, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn = nn.BatchNorm1d(out_channels)
        self.leakyrelu = nn.LeakyReLU(inplace=True)
        self.softmax = nn.Softmax(dim=-1)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm1d(out_channels)
            )
    
    def forward(self, x: torch.Tensor):
        out = self.leakyrelu(self.bn(self.conv1(x)))
        out = self.bn(self.conv2(out))
        out += self.shortcut(x)
        return out


class MixedNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, layers: int, num_heads: int, num_k: int, stride: int):
        super(MixedNet, self).__init__()
        self.cnn = CNNBranch(input_dim,hidden_dim,stride)
        self.transf = TransformerBranch(input_dim,hidden_dim,layers,num_heads,stride)
        self.conv1_3 = nn.Conv1d(hidden_dim, stride*hidden_dim, kernel_size=3, padding=1)
        self.global_pool = nn.AdaptiveAvgPool1d(output_size=output_dim)

    def forward(self, x: torch.Tensor):
        transf_feat = self.transf(x)
        conv_feat, rec_x = self.cnn(x)
        fuse_feat = torch.squeeze(self.global_pool(self.conv1_3(torch.cat([transf_feat,conv_feat],dim=-1))),dim=2)
        return fuse_feat, rec_x 


class HADNet(nn.Module):
    def __init__(self, hidden_dim: int, layers: int, num_heads: int, num_k: int=2, stride: int=3, verbose: bool=True):
        super(HADNet, self).__init__()
        input_dim = output_dim = 1
        self.mix_net = MixedNet(input_dim, hidden_dim, output_dim, layers, num_heads, num_k, stride)
        self.mlp = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=1),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(),
            nn.AdaptiveAvgPool1d(output_dim),
            nn.Conv1d(hidden_dim, output_dim, kernel_size=1),
        )
        self.sigmoid = nn.Sigmoid()
        self.apply(_init_model_weights)
        if verbose:
            print(f'{self._get_name()} - Number of parameters: {self.count_params()}  \n')

    def count_params(self):
        return sum(p.numel() for p in self.parameters())
    
    def forward(self, x: torch.Tensor):
        fuse_feat, rec_x = self.mix_net(x)
        out = self.mlp(torch.unsqueeze(fuse_feat, dim=1))
        pred_out = self.sigmoid(torch.squeeze(out))
        return pred_out, rec_x


def _init_model_weights(m):
    if isinstance(m, nn.Conv1d):
        nn.init.kaiming_normal_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class DBLoss(nn.Module):
    def __init__(self):
        super(DBLoss,self).__init__()

    def forward(self, anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor):
        eps = 1e-8
        pos_center = anchor
        neg_center = torch.mean(negative,dim=0,keepdim=True)
        S_pos = torch.norm(pos_center - positive, p=2, dim=-1).mean()
        S_neg = torch.norm(neg_center - negative, p=2, dim=-1).mean()
        D_pos_neg = torch.norm(pos_center - neg_center, p=2, dim=-1).mean()
        R = (S_pos + S_neg) / (D_pos_neg + eps)
        return R
    
