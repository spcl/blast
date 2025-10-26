import torch
from timing import time_this
from src.spmm import *

class sparse_linear(torch.autograd.Function):
    @staticmethod
    @time_this("forward_product")
    def _forward_product(orig_shape, weight, bcsc_weightT, input_2d, shape0):
        if SparseRowLinear.enable_sparsity and SparseRowLinear.enable_block_spmm and \
            weight.zero_ratio > SparseRowLinear.block_spmm_min_sparse_ratio:
            output = BCSC_SpMM(input_2d.bfloat16(), bcsc_weightT, N=shape0, batch_dim_first=True)
        else:    
            output = torch.mm(input_2d, weight.T)

        return output.view(*orig_shape[:-1], -1)

    @staticmethod
    @time_this("linear_forward")
    def forward(ctx, input, weight, bcsc_weight, bcsc_weightT, bias):
        orig_shape = input.shape
        ctx.orig_shape = orig_shape
        
        # Save tensors for backward
        ctx.save_for_backward(input, weight, bcsc_weight, bias)
        
        # Flatten input for matrix multiplication
        input_2d = input.view(-1, input.shape[-1])
        output= sparse_linear._forward_product(orig_shape, weight, bcsc_weightT, input_2d, weight.shape[0])

        if bias is not None:
            output = output + bias

        return output
  
    @staticmethod
    @time_this("backward_product")
    def _backward_product(orig_shape, weight, bcsc_weight, grad_output_2d, shape1):
        if SparseRowLinear.enable_block_spmm and SparseRowLinear.enable_block_spmm and \
            weight.zero_ratio > SparseRowLinear.block_spmm_min_sparse_ratio:
            grad_input = BCSC_SpMM(grad_output_2d, bcsc_weight, N=shape1, batch_dim_first=True)
        else:
            grad_input = torch.mm(grad_output_2d, weight.bfloat16())

        return grad_input.view(orig_shape)
    
    @staticmethod
    @time_this("linear_backward")
    def backward(ctx, grad_output):
        input, weight, bcsc_weight, bias = ctx.saved_tensors
        
        # Flatten grad_output to 2D for matrix multiplications
        grad_output_2d = grad_output.view(-1, grad_output.shape[-1])
        
        # Compute gradient with respect to the input
        grad_input = sparse_linear._backward_product(
            ctx.orig_shape, weight, bcsc_weight, grad_output_2d, weight.shape[1])
        
        # Compute gradient with respect to the weight
        grad_weight = torch.mm(grad_output_2d.T, input.bfloat16().view(-1, input.shape[-1]))
        
        # Compute gradient with respect to the bias, if applicable
        grad_bias = grad_output_2d.sum(0) if bias is not None else None

        return grad_input, grad_weight, None, None, grad_bias

class SparseRowLinear(torch.nn.Linear):
    # Class variables are changed at run time when replacing dense linear layers with sparse layers
    block_spmm_min_sparse_ratio = 0.0
    enable_sparsity = False
    enable_block_spmm = False
    max_blk_K = 64
    tc_nrows = 64

    def __init__(self, in_features: int, out_features: int, bias: bool = True, **kwargs):
        super(SparseRowLinear, self).__init__(in_features, out_features, bias=bias, **kwargs)
        setattr(self.weight, 'prune_sparse', True)
        setattr(self.weight, "zero_ratio", 0.0)

        self.weight.retain_grad()

        with torch.no_grad():
            self.weight.bcsc_weight = self.weight.to(device="cuda").bfloat16().to_sparse_bsc(
                blocksize=[SparseRowLinear.max_blk_K, SparseRowLinear.tc_nrows])
            self.weight.bcsc_weightT = self.weight.T.to(device="cuda").bfloat16().to_sparse_bsc(
                blocksize=[SparseRowLinear.max_blk_K, SparseRowLinear.tc_nrows])

    def set_layer_number(self, sparse_layer_number):
        self.sparse_layer_num = sparse_layer_number

    def forward(self, x):
        return sparse_linear.apply(x, self.weight, self.weight.bcsc_weight, self.weight.bcsc_weightT, self.bias)