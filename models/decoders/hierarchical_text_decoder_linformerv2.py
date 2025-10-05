import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from einops import rearrange
import numbers
import math

from .decode_head import BaseDecodeHead

# Helper functions from linformer.py
def default(val, default_val):
    return val if val is not None else default_val

def init_(tensor):
    dim = tensor.shape[-1]
    std = 1 / math.sqrt(dim)
    tensor.uniform_(-std, std)
    return tensor

# Linformer self-attention implementation
class LinformerSelfAttention(nn.Module):
    def __init__(self, dim, seq_len, k = 256, heads = 8, dim_head = None, one_kv_head = False, share_kv = False, dropout = 0.):
        super().__init__()
        assert (dim % heads) == 0, 'dimension must be divisible by the number of heads'

        self.seq_len = seq_len
        self.k = k
        self.heads = heads
        dim_head = default(dim_head, dim // heads)
        self.dim_head = dim_head

        self.to_q = nn.Linear(dim, dim_head * heads, bias = False)

        kv_dim = dim_head if one_kv_head else (dim_head * heads)
        self.to_k = nn.Linear(dim, kv_dim, bias = False)
        self.proj_k = nn.Parameter(init_(torch.zeros(seq_len, k)))

        self.share_kv = share_kv
        if not share_kv:
            self.to_v = nn.Linear(dim, kv_dim, bias = False)
            self.proj_v = nn.Parameter(init_(torch.zeros(seq_len, k)))

        self.dropout = nn.Dropout(dropout)
        self.to_out = nn.Linear(dim_head * heads, dim)

    def forward(self, x, context = None, **kwargs):
        b, n, d, d_h, h, k = *x.shape, self.dim_head, self.heads, self.k

        kv_len = n if context is None else context.shape[1]
        assert kv_len <= self.seq_len, f'the sequence length of the key / values must be {self.seq_len} - {kv_len} given'

        queries = self.to_q(x)

        proj_seq_len = lambda args: torch.einsum('bnd,nk->bkd', *args)

        kv_input = x if context is None else context

        keys = self.to_k(kv_input)
        values = self.to_v(kv_input) if not self.share_kv else keys

        kv_projs = (self.proj_k, self.proj_v if not self.share_kv else self.proj_k)

        if kv_len < self.seq_len:
            kv_projs = map(lambda t: t[:kv_len], kv_projs)

        keys, values = map(proj_seq_len, zip((keys, values), kv_projs))

        queries = queries.reshape(b, n, h, -1).transpose(1, 2)

        merge_key_values = lambda t: t.reshape(b, k, -1, d_h).transpose(1, 2).expand(-1, h, -1, -1)
        keys, values = map(merge_key_values, (keys, values))

        dots = torch.einsum('bhnd,bhkd->bhnk', queries, keys) * (d_h ** -0.5)
        attn = dots.softmax(dim=-1)
        attn = self.dropout(attn)
        out = torch.einsum('bhnk,bhkd->bhnd', attn, values)

        out = out.transpose(1, 2).reshape(b, n, -1)
        return self.to_out(out)

# Original decoder helper modules
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias

class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type='WithBias'):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            raise NotImplementedError
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)

class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=2.66, bias=False):
        super(FeedForward, self).__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1, groups=hidden_features, bias=bias)
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x = self.dwconv(x)
        x = F.gelu(x)
        x = self.project_out(x)
        return x

# MODIFIED: Attention module now wraps LinformerSelfAttention
class Attention(nn.Module):
    def __init__(self, dim, num_heads, seq_len, k=256, dropout=0.):
        super(Attention, self).__init__()
        self.attn = LinformerSelfAttention(
            dim=dim,
            seq_len=seq_len,
            k=k,
            heads=num_heads,
            dropout=dropout
        )

    def forward(self, x):
        b, c, h, w = x.shape
        x_reshaped = to_3d(x)
        out_reshaped = self.attn(x_reshaped)
        out = to_4d(out_reshaped, h, w)
        return out

# MODIFIED: TransformerBlock now takes seq_len and k for Linformer
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, seq_len, k=256, ffn_expansion_factor=2.66, bias=False, LayerNorm_type='WithBias'):
        super(TransformerBlock, self).__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, seq_len=seq_len, k=k)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat * 4, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelShuffle(2)
        )

    def forward(self, x):
        return self.body(x)

class TextGuidanceModule(nn.Module):
    def __init__(self, text_embed_dim, visual_channels):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(text_embed_dim, visual_channels),
            nn.ReLU(),
            nn.Linear(visual_channels, 2 * visual_channels)
        )

    def forward(self, visual_features, text_embedding):
        mod_params = self.mlp(text_embedding)
        gamma, beta = torch.chunk(mod_params, 2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return (1 + gamma) * visual_features + beta

# MODIFIED: HierarchicalTextDecoder now requires seq_lens for Linformer initialization
class HierarchicalTextDecoder(BaseDecodeHead):
    def __init__(self, num_transformer_blocks=2, text_embed_dim=768, seq_lens=None, linformer_k=256, **kwargs):
        super(HierarchicalTextDecoder, self).__init__(input_transform="multiple_select", **kwargs)
        
        if seq_lens is None:
            raise ValueError("`seq_lens` must be provided for the Linformer attention mechanism. It should be a list of 3 integers for stages 2, 3, and 4.")
        if len(seq_lens) != 3:
            raise ValueError(f"`seq_lens` must contain 3 integers, but got {len(seq_lens)}.")
        
        s2_seq_len, s3_seq_len, s4_seq_len = seq_lens
        self.text_embed_dim = text_embed_dim
        s2_channels, s3_channels, s4_channels = self.in_channels 
        
        # Decoder for Level 4
        self.prompt_guidance_4 = TextGuidanceModule(self.text_embed_dim, s4_channels)
        self.decoder_level4 = nn.Sequential(*[
            TransformerBlock(dim=s4_channels, num_heads=8, seq_len=s4_seq_len, k=linformer_k) for _ in range(num_transformer_blocks)
        ])
        
        # Decoder for Level 3
        self.up4_3_new = nn.ConvTranspose2d(s4_channels, s3_channels, kernel_size=4, stride=2, padding=1)
        self.prompt_guidance_3 = TextGuidanceModule(self.text_embed_dim, s3_channels)
        self.reduce_chan_level3 = nn.Conv2d(s3_channels * 2, s3_channels, kernel_size=1, bias=False)
        self.decoder_level3 = nn.Sequential(*[
            TransformerBlock(dim=s3_channels, num_heads=4, seq_len=s3_seq_len, k=linformer_k) for _ in range(num_transformer_blocks)
        ])

        # Decoder for Level 2
        self.up3_2_new = nn.ConvTranspose2d(s3_channels, s2_channels, kernel_size=4, stride=2, padding=1)
        self.prompt_guidance_2 = TextGuidanceModule(self.text_embed_dim, s2_channels)
        self.reduce_chan_level2 = nn.Conv2d(s2_channels * 2, s2_channels, kernel_size=1, bias=False)
        self.decoder_level2 = nn.Sequential(*[
            TransformerBlock(dim=s2_channels, num_heads=2, seq_len=s2_seq_len, k=linformer_k) for _ in range(num_transformer_blocks)
        ])

        # Final Refinement and Output
        self.refinement = TransformerBlock(dim=s2_channels, num_heads=2, seq_len=s2_seq_len, k=linformer_k)
        self.output_conv = ConvModule(
            s2_channels, self.channels, 1,
            conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=self.act_cfg
        )


    def forward(self, inputs, text_embedding):
        features_s2, features_s3, features_s4 = self._transform_inputs(inputs)

        modulated_s4 = self.prompt_guidance_4(features_s4, text_embedding)
        decoded_s4 = self.decoder_level4(modulated_s4)

        upsampled_from_s4 = self.up4_3_new(decoded_s4)
        modulated_upsampled_3 = self.prompt_guidance_3(upsampled_from_s4, text_embedding)
        concatenated_s3 = torch.cat([modulated_upsampled_3, features_s3], dim=1)
        reduced_s3 = self.reduce_chan_level3(concatenated_s3)
        decoded_s3 = self.decoder_level3(reduced_s3)

        upsampled_from_s3 = self.up3_2_new(decoded_s3)
        modulated_upsampled_2 = self.prompt_guidance_2(upsampled_from_s3, text_embedding)
        concatenated_s2 = torch.cat([modulated_upsampled_2, features_s2], dim=1)
        reduced_s2 = self.reduce_chan_level2(concatenated_s2)
        decoded_s2 = self.decoder_level2(reduced_s2)
        
        refined_features = self.refinement(decoded_s2)
        output = self.output_conv(refined_features)
        output = self.cls_seg(output)
        
        return output