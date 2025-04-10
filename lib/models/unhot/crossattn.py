from functools import partial
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import Mlp, DropPath

# from torch import Tensor, Size
# from typing import Union, List

from einops import rearrange

try:
    from flash_attn import flash_attn_qkvpacked_func, flash_attn_kvpacked_func, flash_attn_func
    has_flash_attn = True
except ImportError:
    has_flash_attn = False
    
try:
    import xformers.ops as xops
    has_xformers = True
except ImportError:
    has_xformers = False

try:
    from torch.nn.functional import scaled_dot_product_attention
    has_torchfunc = True
except ImportError:
    has_torchfunc = False


has_flash_attn = False
has_xformers = False



class CrossAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        scale = None,
        qkv_bias = False,
        attn_drop=0.0,
        proj_drop=0.0,
        **kwargs,
    ):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} not divisible by num_heads {num_heads}"
        self.num_heads = num_heads

        self.use_flash_attn = has_flash_attn
        self.use_xformers = has_xformers and (dim // num_heads) % 32 == 0
        self.use_torchfunc = has_torchfunc

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, 2 * dim, bias=qkv_bias)
        self.attn_drop = attn_drop

        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.attn_viz = nn.Identity() 


    def forward(self, x, c):
        B, N, C = x.shape        
        B, M, _ = c.shape 
        
        if self.use_flash_attn:
            q = self.q(c)
            kv = self.kv(x)
            q = rearrange(q, "B M (h d) -> B M h d", h=self.num_heads).contiguous()
            kv = rearrange(kv, "B N (x h d) -> B N x h d", x=2, h=self.num_heads).contiguous()
            
            c = flash_attn_kvpacked_func(q, kv)
            c = rearrange(c, "B M h d -> B M (h d)").contiguous()
            c = self.proj(c)
        elif self.use_xformers:
            q = self.q(c)
            kv = self.kv(x)
            q = rearrange(q, "B M (h d) -> B M h d", h=self.num_heads).contiguous()
            kv = rearrange(kv, "B N (x h d) -> x B N h d", x=2, h=self.num_heads).contiguous()
            k, v = kv[0], kv[1]
            
            c = xops.memory_efficient_attention(q, k, v)
            c = rearrange(c, "B M h d -> B M (h d)").contiguous()
            c = self.proj(c)
        elif self.use_torchfunc:
            q = self.q(c)
            kv = self.kv(x)
            q = rearrange(q, "B M (h d) -> B h M d", h=self.num_heads).contiguous()
            kv = rearrange(kv, "B N (x h d) -> x B h N d", x=2, h=self.num_heads).contiguous()
            k, v = kv[0], kv[1]
            
            c = F.scaled_dot_product_attention(q, k, v)
            c = rearrange(c, "B h M d -> B M (h d)").contiguous()
            c = self.proj(c)
        else:
            q = self.q(c)
            kv = self.kv(x)
            q = rearrange(q, "B M (h d) -> B h M d", h=self.num_heads).contiguous()
            kv = rearrange(kv, "B N (x h d) -> x B h N d", x=2, h=self.num_heads).contiguous()
            k, v = kv[0], kv[1]
            
            c = scaled_dot_product_attention(q, k, v)
            c = rearrange(c, "B h M d -> B M (h d)").contiguous()
            c = self.proj(c)
        return c

class SpectralAggregationBlock(nn.Module):

    def __init__(self, dim, num_heads, num_template_tokens, num_search_tokens, mlp_ratio=3., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, random_agg_token=False):
        super().__init__()
        self.norm1_1 = norm_layer(dim)
        self.norm1_2 = norm_layer(num_template_tokens)
        self.norm1_3 = norm_layer(num_search_tokens)

        self.spatial_attn = CrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.spectral_attn_z = CrossAttention(num_template_tokens, num_heads=7, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.spectral_attn_x = CrossAttention(num_search_tokens, num_heads=4, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)

        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2_1 = norm_layer(dim)
        self.norm2_2 = norm_layer(num_template_tokens)
        self.norm2_3 = norm_layer(num_search_tokens)

        mlp_hidden_dim = int(dim * mlp_ratio)
        mlp_hidden_dim2 = int(num_template_tokens * mlp_ratio)
        mlp_hidden_dim3 = int(num_search_tokens * mlp_ratio)

        self.mlp1 = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.mlp2 = Mlp(in_features=num_template_tokens, hidden_features=mlp_hidden_dim2, act_layer=act_layer, drop=drop)
        self.mlp3 = Mlp(in_features=num_search_tokens, hidden_features=mlp_hidden_dim3, act_layer=act_layer, drop=drop)

        self.factor_spatial_z = nn.Parameter(torch.tensor(1.0), requires_grad=True)
        self.factor_spectral_z = nn.Parameter(torch.tensor(1.0), requires_grad=True)
        self.factor_spatial_x = nn.Parameter(torch.tensor(1.0), requires_grad=True)
        self.factor_spectral_x = nn.Parameter(torch.tensor(1.0), requires_grad=True)

        self.random_agg_token = random_agg_token

    def forward(self, z, x):
        # z,x:   [B, L, G-1, C] after adding positional encoding
        # out: [B, L, C]
        B,Lz,_,C = z.shape
        B,Lx,_,C = x.shape
        if self.random_agg_token:
            agg_token_spatial_x = nn.Parameter(torch.randn(B, Lx, C)).to(z.device)  # (1, 1, dim)
            agg_token_spectral_x = nn.Parameter(torch.randn(B, C, Lx)).to(z.device)  # (1, 1, dim)
            agg_token_spatial_z = nn.Parameter(torch.randn(B, Lz, C)).to(z.device)  # (1, 1, dim)
            agg_token_spectral_z = nn.Parameter(torch.randn(B, C, Lz)).to(z.device)  # (1, 1, dim)
        else:
            agg_token_spatial_x = x.mean(dim=2)  # [B, L, C]
            agg_token_spectral_x = agg_token_spatial_x.transpose(-1, -2)  # [B, C, L]
            agg_token_spatial_z = z.mean(dim=2)  # [B, L, C]
            agg_token_spectral_z = agg_token_spatial_z.transpose(-1, -2)  # [B, C, L]


        # spatial_x = rearrange(x, "b l g c -> b (l g) c").contiguous()   # (B,N,C)
        # spectral_x = rearrange(x, "b l g c -> b (g c) l").contiguous()  # (B,C,N)
        # spatial_z = rearrange(z, "b l g c -> b (l g) c").contiguous()   # (B,N,C)
        # spectral_z = rearrange(z, "b l g c -> b (g c) l").contiguous()  # (B,C,N)
        spatial_x = rearrange(x, "b l g c -> b (g l) c").contiguous()   # (B,N,C)
        spectral_x = rearrange(x, "b l g c -> b (g c) l").contiguous()  # (B,C,N)
        spatial_z = rearrange(z, "b l g c -> b (g l) c").contiguous()   # (B,N,C)
        spectral_z = rearrange(z, "b l g c -> b (g c) l").contiguous()  # (B,C,N)

        # spatial attention is sharing weights
        agg_token_spatial_x = agg_token_spatial_x + self.drop_path(self.spatial_attn(self.norm1_1(spatial_x), self.norm1_1(agg_token_spatial_x)))
        agg_token_spatial_x = agg_token_spatial_x + self.drop_path(self.mlp1(self.norm2_1(agg_token_spatial_x)))

        agg_token_spatial_z = agg_token_spatial_z + self.drop_path(self.spatial_attn(self.norm1_1(spatial_z), self.norm1_1(agg_token_spatial_z)))
        agg_token_spatial_z = agg_token_spatial_z + self.drop_path(self.mlp1(self.norm2_1(agg_token_spatial_z)))

        # spectral attention is weight-independent
        agg_token_spectral_z = agg_token_spectral_z + self.drop_path(self.spectral_attn_z(self.norm1_2(spectral_z), self.norm1_2(agg_token_spectral_z)))
        agg_token_spectral_z = agg_token_spectral_z + self.drop_path(self.mlp2(self.norm2_2(agg_token_spectral_z)))

        agg_token_spectral_x = agg_token_spectral_x + self.drop_path(self.spectral_attn_x(self.norm1_3(spectral_x), self.norm1_3(agg_token_spectral_x)))
        agg_token_spectral_x = agg_token_spectral_x + self.drop_path(self.mlp3(self.norm2_3(agg_token_spectral_x)))

        z_out = self.factor_spatial_z * agg_token_spatial_z + self.factor_spectral_z * agg_token_spectral_z.transpose(-1, -2)
        x_out = self.factor_spatial_x * agg_token_spatial_x + self.factor_spectral_x * agg_token_spectral_x.transpose(-1, -2)

        return z_out, x_out

class SpectralAggregationBlockWithoutSpatial(nn.Module):

    def __init__(self, dim, num_heads, num_template_tokens, num_search_tokens, mlp_ratio=3., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        # self.norm1_1 = norm_layer(dim)
        self.norm1_2 = norm_layer(num_template_tokens)
        self.norm1_3 = norm_layer(num_search_tokens)

        # self.spatial_attn = CrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.spectral_attn_z = CrossAttention(num_template_tokens, num_heads=7, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.spectral_attn_x = CrossAttention(num_search_tokens, num_heads=4, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)

        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        # self.norm2_1 = norm_layer(dim)
        self.norm2_2 = norm_layer(num_template_tokens)
        self.norm2_3 = norm_layer(num_search_tokens)

        # mlp_hidden_dim = int(dim * mlp_ratio)
        mlp_hidden_dim2 = int(num_template_tokens * mlp_ratio)
        mlp_hidden_dim3 = int(num_search_tokens * mlp_ratio)

        # self.mlp1 = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.mlp2 = Mlp(in_features=num_template_tokens, hidden_features=mlp_hidden_dim2, act_layer=act_layer, drop=drop)
        self.mlp3 = Mlp(in_features=num_search_tokens, hidden_features=mlp_hidden_dim3, act_layer=act_layer, drop=drop)

        # self.factor_spatial_z = nn.Parameter(torch.tensor(1.0), requires_grad=True)
        self.factor_spectral_z = nn.Parameter(torch.tensor(1.0), requires_grad=True)
        # self.factor_spatial_x = nn.Parameter(torch.tensor(1.0), requires_grad=True)
        self.factor_spectral_x = nn.Parameter(torch.tensor(1.0), requires_grad=True)

    def forward(self, z, x):
        # z,x:   [B, L, G-1, C] after adding positional encoding
        # out: [B, L, C]
        # agg_token_spatial_x = x.mean(dim=2)  # [B, L, C]
        agg_token_spectral_x = x.mean(dim=2).transpose(-1, -2)   # [B, C, L]
        # agg_token_spatial_z = z.mean(dim=2)  # [B, L, C]
        agg_token_spectral_z = z.mean(dim=2).transpose(-1, -2)   # [B, C, L]

        # spatial_x = rearrange(x, "b l g c -> b (l g) c").contiguous()   # (B,N,C)
        # spectral_x = rearrange(x, "b l g c -> b (g c) l").contiguous()  # (B,C,N)
        # spatial_z = rearrange(z, "b l g c -> b (l g) c").contiguous()   # (B,N,C)
        # spectral_z = rearrange(z, "b l g c -> b (g c) l").contiguous()  # (B,C,N)
        # spatial_x = rearrange(x, "b l g c -> b (g l) c").contiguous()   # (B,N,C)
        spectral_x = rearrange(x, "b l g c -> b (g c) l").contiguous()  # (B,C,N)
        # spatial_z = rearrange(z, "b l g c -> b (g l) c").contiguous()   # (B,N,C)
        spectral_z = rearrange(z, "b l g c -> b (g c) l").contiguous()  # (B,C,N)

        # spatial attention is sharing weights
        # agg_token_spatial_x = agg_token_spatial_x + self.drop_path(self.spatial_attn(self.norm1_1(spatial_x), self.norm1_1(agg_token_spatial_x)))
        # agg_token_spatial_x = agg_token_spatial_x + self.drop_path(self.mlp1(self.norm2_1(agg_token_spatial_x)))
        #
        # agg_token_spatial_z = agg_token_spatial_z + self.drop_path(self.spatial_attn(self.norm1_1(spatial_z), self.norm1_1(agg_token_spatial_z)))
        # agg_token_spatial_z = agg_token_spatial_z + self.drop_path(self.mlp1(self.norm2_1(agg_token_spatial_z)))

        # spectral attention is weight-independent
        agg_token_spectral_z = agg_token_spectral_z + self.drop_path(self.spectral_attn_z(self.norm1_2(spectral_z), self.norm1_2(agg_token_spectral_z)))
        agg_token_spectral_z = agg_token_spectral_z + self.drop_path(self.mlp2(self.norm2_2(agg_token_spectral_z)))

        agg_token_spectral_x = agg_token_spectral_x + self.drop_path(self.spectral_attn_x(self.norm1_3(spectral_x), self.norm1_3(agg_token_spectral_x)))
        agg_token_spectral_x = agg_token_spectral_x + self.drop_path(self.mlp3(self.norm2_3(agg_token_spectral_x)))

        z_out = self.factor_spectral_z * agg_token_spectral_z.transpose(-1, -2)  # self.factor_spatial_z * agg_token_spatial_z +
        x_out = self.factor_spectral_x * agg_token_spectral_x.transpose(-1, -2)  # self.factor_spatial_x * agg_token_spatial_x +

        return z_out, x_out

class SpectralAggregationBlockWithoutSpectral(nn.Module):

    def __init__(self, dim, num_heads, num_template_tokens, num_search_tokens, mlp_ratio=3., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1_1 = norm_layer(dim)
        # self.norm1_2 = norm_layer(num_template_tokens)
        # self.norm1_3 = norm_layer(num_search_tokens)

        self.spatial_attn = CrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        # self.spectral_attn_z = CrossAttention(num_template_tokens, num_heads=7, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        # self.spectral_attn_x = CrossAttention(num_search_tokens, num_heads=4, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)

        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2_1 = norm_layer(dim)
        # self.norm2_2 = norm_layer(num_template_tokens)
        # self.norm2_3 = norm_layer(num_search_tokens)

        mlp_hidden_dim = int(dim * mlp_ratio)
        # mlp_hidden_dim2 = int(num_template_tokens * mlp_ratio)
        # mlp_hidden_dim3 = int(num_search_tokens * mlp_ratio)

        self.mlp1 = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        # self.mlp2 = Mlp(in_features=num_template_tokens, hidden_features=mlp_hidden_dim2, act_layer=act_layer, drop=drop)
        # self.mlp3 = Mlp(in_features=num_search_tokens, hidden_features=mlp_hidden_dim3, act_layer=act_layer, drop=drop)

        self.factor_spatial_z = nn.Parameter(torch.tensor(1.0), requires_grad=True)
        # self.factor_spectral_z = nn.Parameter(torch.tensor(1.0), requires_grad=True)
        self.factor_spatial_x = nn.Parameter(torch.tensor(1.0), requires_grad=True)
        # self.factor_spectral_x = nn.Parameter(torch.tensor(1.0), requires_grad=True)

    def forward(self, z, x):
        # z,x:   [B, L, G-1, C] after adding positional encoding
        # out: [B, L, C]
        agg_token_spatial_x = x.mean(dim=2)  # [B, L, C]
        # agg_token_spectral_x = agg_token_spatial_x.transpose(-1, -2)   # [B, C, L]
        agg_token_spatial_z = z.mean(dim=2)  # [B, L, C]
        # agg_token_spectral_z = agg_token_spatial_z.transpose(-1, -2)   # [B, C, L]

        # spatial_x = rearrange(x, "b l g c -> b (l g) c").contiguous()   # (B,N,C)
        # spectral_x = rearrange(x, "b l g c -> b (g c) l").contiguous()  # (B,C,N)
        # spatial_z = rearrange(z, "b l g c -> b (l g) c").contiguous()   # (B,N,C)
        # spectral_z = rearrange(z, "b l g c -> b (g c) l").contiguous()  # (B,C,N)
        spatial_x = rearrange(x, "b l g c -> b (g l) c").contiguous()   # (B,N,C)
        # spectral_x = rearrange(x, "b l g c -> b (g c) l").contiguous()  # (B,C,N)
        spatial_z = rearrange(z, "b l g c -> b (g l) c").contiguous()   # (B,N,C)
        # spectral_z = rearrange(z, "b l g c -> b (g c) l").contiguous()  # (B,C,N)

        # spatial attention is sharing weights
        agg_token_spatial_x = agg_token_spatial_x + self.drop_path(self.spatial_attn(self.norm1_1(spatial_x), self.norm1_1(agg_token_spatial_x)))
        agg_token_spatial_x = agg_token_spatial_x + self.drop_path(self.mlp1(self.norm2_1(agg_token_spatial_x)))

        agg_token_spatial_z = agg_token_spatial_z + self.drop_path(self.spatial_attn(self.norm1_1(spatial_z), self.norm1_1(agg_token_spatial_z)))
        agg_token_spatial_z = agg_token_spatial_z + self.drop_path(self.mlp1(self.norm2_1(agg_token_spatial_z)))

        # spectral attention is weight-independent
        # agg_token_spectral_z = agg_token_spectral_z + self.drop_path(self.spectral_attn_z(self.norm1_2(spectral_z), self.norm1_2(agg_token_spectral_z)))
        # agg_token_spectral_z = agg_token_spectral_z + self.drop_path(self.mlp2(self.norm2_2(agg_token_spectral_z)))
        #
        # agg_token_spectral_x = agg_token_spectral_x + self.drop_path(self.spectral_attn_x(self.norm1_3(spectral_x), self.norm1_3(agg_token_spectral_x)))
        # agg_token_spectral_x = agg_token_spectral_x + self.drop_path(self.mlp3(self.norm2_3(agg_token_spectral_x)))

        z_out = self.factor_spatial_z * agg_token_spatial_z # + self.factor_spectral_z * agg_token_spectral_z.transpose(-1, -2)
        x_out = self.factor_spatial_x * agg_token_spatial_x # + self.factor_spectral_x * agg_token_spectral_x.transpose(-1, -2)

        return z_out, x_out


if __name__ == '__main__':
    model = SpectralAggregationBlock(512,8,49,196)
    z = torch.randn(1,49, 4, 512)
    x = torch.randn(1,196, 4, 512)
    oz, ox = model(z, x)
    print(oz.shape)
    print(ox.shape)