import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmseg.ops import resize
from einops import rearrange
import numbers
import math

from .decode_head import BaseDecodeHead

# ##########################################################################
# ## HELPER MODULES FROM SOFT IMPLEMENTATION (No changes here)
# ##########################################################################

def newton_inv(mat, iter=20):
    P = mat
    I = torch.eye(mat.size(-1), device=mat.device)
    P = P + 0.001 * I 
    V = (1 / torch.max(torch.sum(P, dim=-1)))[..., None, None] * P 
    for i in range(iter):
        V = 2 * V - V @ P @ V
    return V

class _NewtonInverseKernel(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mat, iter=20):
        with torch.no_grad():
            output = newton_inv(mat, iter)
        ctx.save_for_backward(mat, output)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        mat, inverse = ctx.saved_tensors
        grad_mat = None
        if ctx.needs_input_grad[0]:
            grad_mat = - (inverse.transpose(-1, -2) @ grad_output @ inverse.transpose(-1, -2))
        return grad_mat, None

def newton_inverse_kernel(input_mat, iter=20):
    return _NewtonInverseKernel.apply(input_mat, iter)

def subtraction_gaussian_kernel(q, k_transposed):
    q_norm_sq = torch.sum(q ** 2, dim=-1, keepdim=True)
    k = k_transposed.transpose(-1, -2)
    k_norm_sq = torch.sum(k ** 2, dim=-1, keepdim=True)
    k_norm_sq_t = k_norm_sq.transpose(-1, -2)
    dot_product = torch.matmul(q, k_transposed)
    dist_sq = q_norm_sq - 2 * dot_product + k_norm_sq_t
    return F.relu(dist_sq)

# ##########################################################################
# ## Helper Modules (Unchanged)
# ##########################################################################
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

# ##########################################################################
# ## Correct SOFTAttention Module (STABILITY FIXES APPLIED)
# ##########################################################################
class SOFTAttention(nn.Module):
    def __init__(self, dim, num_heads, sample_ratio, max_iter=20, bias=False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.sample_ratio = sample_ratio
        self.max_iter = max_iter

        self.W_q = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.W_v = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

        self.Qlandmark_op = nn.Conv2d(self.head_dim, self.head_dim, 
                                      kernel_size=self.sample_ratio, 
                                      stride=self.sample_ratio, 
                                      bias=False)
        self.Qnorm_act = nn.Sequential(nn.LayerNorm(self.head_dim), nn.GELU())

        self.proj_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape

        q = self.W_q(x)
        v = self.W_v(x)
        
        q = rearrange(q, 'b (head dim) h w -> b head (h w) dim', head=self.num_heads)
        v = rearrange(v, 'b (head dim) h w -> b head (h w) dim', head=self.num_heads)

        # ✅ STABILITY FIX 1: Add epsilon to prevent division by zero
        q = q / (math.sqrt(math.sqrt(self.head_dim)) + 1e-6)
        k = q

        q_for_sampling = rearrange(q, 'b head (h w) dim -> (b head) dim h w', h=h, w=w)
        q_landmarks = self.Qlandmark_op(q_for_sampling)
        q_landmarks = rearrange(q_landmarks, '(b head) dim h w -> b head (h w) dim', head=self.num_heads)
        q_landmarks = self.Qnorm_act(q_landmarks)
        k_landmarks = q_landmarks

        kernel_1_dist = subtraction_gaussian_kernel(q, k_landmarks.transpose(-1, -2).contiguous())
        kernel_1_ = torch.exp(-kernel_1_dist / 2)
        
        kernel_2_dist = subtraction_gaussian_kernel(q_landmarks, k_landmarks.transpose(-1, -2).contiguous())
        kernel_2_ = torch.exp(-kernel_2_dist / 2)
        
        # ✅ STABILITY FIX 2: Add epsilon to the diagonal to make the matrix invertible
        m_dim = kernel_2_.shape[-1]
        eps = 1e-5
        identity = torch.eye(m_dim, device=kernel_2_.device, dtype=kernel_2_.dtype)
        kernel_2_ = kernel_2_ + eps * identity.unsqueeze(0).unsqueeze(0)
        
        kernel_3_ = kernel_1_.transpose(-1, -2)

        kernel_2_inv = newton_inverse_kernel(kernel_2_, self.max_iter)

        output = torch.matmul(torch.matmul(kernel_1_, kernel_2_inv), torch.matmul(kernel_3_, v))

        output = rearrange(output, 'b head (h w) dim -> b (head dim) h w', h=h, w=w)
        output = self.proj_out(output)

        return output

# ##########################################################################
# ## TransformerBlock and Decoder (No changes here)
# ##########################################################################
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, sample_ratio, ffn_expansion_factor=2.66, bias=False, LayerNorm_type='WithBias'):
        super(TransformerBlock, self).__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = SOFTAttention(dim, num_heads, sample_ratio=sample_ratio, bias=bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

class HierarchicalTextDecoder(BaseDecodeHead):
    def __init__(self, num_transformer_blocks=2, text_embed_dim=512, sample_ratios=[2, 2, 2], **kwargs):
        super(HierarchicalTextDecoder, self).__init__(input_transform="multiple_select", **kwargs)
        
        self.text_embed_dim = text_embed_dim
        s2_channels, s3_channels, s4_channels = self.in_channels 
        
        self.prompt_guidance_4 = TextGuidanceModule(self.text_embed_dim, s4_channels)
        self.decoder_level4 = nn.Sequential(*[
            TransformerBlock(dim=s4_channels, num_heads=8, sample_ratio=sample_ratios[0]) 
            for _ in range(num_transformer_blocks)
        ])
        
        self.up4_3 = nn.ConvTranspose2d(s4_channels, s3_channels, kernel_size=4, stride=2, padding=1)
        self.prompt_guidance_3 = TextGuidanceModule(self.text_embed_dim, s3_channels)
        self.reduce_chan_level3 = nn.Conv2d(s3_channels * 2, s3_channels, kernel_size=1, bias=False)
        self.decoder_level3 = nn.Sequential(*[
            TransformerBlock(dim=s3_channels, num_heads=4, sample_ratio=sample_ratios[1]) 
            for _ in range(num_transformer_blocks)
        ])

        self.up3_2 = nn.ConvTranspose2d(s3_channels, s2_channels, kernel_size=4, stride=2, padding=1)
        self.prompt_guidance_2 = TextGuidanceModule(self.text_embed_dim, s2_channels)
        self.reduce_chan_level2 = nn.Conv2d(s2_channels * 2, s2_channels, kernel_size=1, bias=False)
        self.decoder_level2 = nn.Sequential(*[
            TransformerBlock(dim=s2_channels, num_heads=2, sample_ratio=sample_ratios[2]) 
            for _ in range(num_transformer_blocks)
        ])

        self.refinement = TransformerBlock(dim=s2_channels, num_heads=2, sample_ratio=sample_ratios[2])
        self.output_conv = ConvModule(
            s2_channels, self.channels, 1,
            conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=self.act_cfg
        )

    def forward(self, inputs, text_embedding):
        features_s2, features_s3, features_s4 = self._transform_inputs(inputs)
        
        modulated_s4 = self.prompt_guidance_4(features_s4, text_embedding)
        decoded_s4 = self.decoder_level4(modulated_s4)
        
        upsampled_from_s4 = self.up4_3(decoded_s4)
        modulated_upsampled_3 = self.prompt_guidance_3(upsampled_from_s4, text_embedding)
        concatenated_s3 = torch.cat([modulated_upsampled_3, features_s3], dim=1)
        reduced_s3 = self.reduce_chan_level3(concatenated_s3)
        decoded_s3 = self.decoder_level3(reduced_s3)
        
        upsampled_from_s3 = self.up3_2(decoded_s3)
        modulated_upsampled_2 = self.prompt_guidance_2(upsampled_from_s3, text_embedding)
        concatenated_s2 = torch.cat([modulated_upsampled_2, features_s2], dim=1)
        reduced_s2 = self.reduce_chan_level2(concatenated_s2)
        decoded_s2 = self.decoder_level2(reduced_s2)
        
        refined_features = self.refinement(decoded_s2)
        output = self.output_conv(refined_features)
        output = self.cls_seg(output)
        
        return output