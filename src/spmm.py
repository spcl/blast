import torch
import triton
import triton.language as tl
import numpy as np
from dataclasses import dataclass
from einops import rearrange

# check if cuda is available
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
    
    
def from_block_sparsity_mask(block_sparsity_mask: torch.tensor, block_size: int, dtype: torch.bfloat16) -> torch.sparse_bsc_tensor:
    blkM, blkN = block_sparsity_mask.shape[:2]
    M, N = blkM * block_size, blkN * block_size
        # Get the column indices of non-zero elements
    col_indices = torch.arange(block_sparsity_mask.size(1), device="cuda").repeat_interleave(block_sparsity_mask.size(0))
    
    # Get the row indices of non-zero elements
    row_indices = torch.arange(block_sparsity_mask.size(0), device="cuda").repeat(block_sparsity_mask.size(1))
    
    # Flatten and filter by the non-zero mask
    nnz_mask_flat = block_sparsity_mask.t().flatten()  # Transpose A for column-major ordering
    rowIdx = row_indices[nnz_mask_flat]
    col_indices = col_indices[nnz_mask_flat]
    
    # Compute colPtr using cumulative sum
    col_counts = block_sparsity_mask.sum(dim=0)  # Number of non-zero elements per column
    colPtr = torch.cat([torch.tensor([0], device="cuda"), col_counts.cumsum(dim=0)])
    
    values = torch.zeros((rowIdx.size(0), block_size, block_size), dtype=dtype, device="cuda")
    
    return torch.sparse_bsc_tensor(colPtr, rowIdx, values, dtype=dtype)
        
def update_values_from_dense(bcsc: torch.sparse_bsc_tensor, dense_weight: torch.tensor):    
    # print(f"bcsc: {bcsc}")
    # print(f"bcsc.row_indices(): {bcsc.row_indices()}")
    # print(f"bcsc.row_indices(): {bcsc.row_indices()()}")
    num_blocks = len(bcsc.row_indices())
    block_size = bcsc.values()[0].shape[0]

    # Step 1: Compute block coordinates
    col_indices = torch.arange(len(bcsc.ccol_indices()) - 1, device="cuda")
    col_indices = col_indices.repeat_interleave(bcsc.ccol_indices()[1:] - bcsc.ccol_indices()[:-1])
    row_indices = bcsc.row_indices()

    # Step 2: Create row and column ranges (ensure correct indexing)
    row_range = torch.arange(block_size, device="cuda").view(1, block_size, 1) + row_indices.view(-1, 1, 1) * block_size
    col_range = torch.arange(block_size, device="cuda").view(1, 1, block_size) + col_indices.view(-1, 1, 1) * block_size

    # Step 3: Gather blocks using correct row-major indexing
    block_rows = row_range.expand(num_blocks, block_size, block_size)
    block_cols = col_range.expand(num_blocks, block_size, block_size)
    dense_weight = dense_weight.to(bcsc.values().dtype)
    bcsc.values = dense_weight[block_rows, block_cols].contiguous().to(device="cuda")



def sparsity_mask_from_sparse_weight(W: torch.tensor, block_size: int):
    """
    Create a sparsity mask and a block sparsity mask from a sparse weight matrix
    """
    M, N = W.shape
    M_blocks, N_blocks = cdiv(M, block_size), cdiv(N, block_size)
    # if the weight is already dense, return a dense sparsity mask
    if W.count_nonzero() / W.numel() > 0.5:
        sparsity_mask = torch.ones((M, N), dtype=torch.bool, device=device)
        block_sparsity_mask = torch.ones((M_blocks, N_blocks), dtype=torch.bool, device=device)
        print(f"sparsity mask from sparse weight. Returning dense sparsity mask.")
        return sparsity_mask, block_sparsity_mask
    block_sparsity_mask = torch.zeros((M_blocks, N_blocks), dtype=torch.bool, device=device)
    for i in range(M_blocks):
        for j in range(N_blocks):
            block_sparsity_mask[i, j] = torch.any(W[i * block_size: (i + 1) * block_size, j * block_size: (j + 1) * block_size])
    sparsity_mask, block_sparsity_mask = block_sparsity_mask_to_sparsity_mask(block_sparsity_mask, M, N, block_size)
    return sparsity_mask, block_sparsity_mask    


def cdiv(a, b):
    return (a-1) // b + 1


def block_sparsity_mask_to_sparsity_mask(
    block_sparsity_mask: torch.tensor,
    M: int,
    N: int,
    block_size: int
):
    M_blk = M // block_size
    N_blk = N // block_size
    
    if len(block_sparsity_mask.shape) == 1:
        block_sparsity_mask = block_sparsity_mask.view(M_blk, N_blk)
    
    sparsity_mask = block_sparsity_mask.unsqueeze(-1).unsqueeze(-1).\
            expand(-1, -1, block_size, block_size)
    
    sparsity_mask = rearrange(sparsity_mask,
                    "m n h w -> (m h) (n w)",
                    m=M_blk, n=N_blk, h=block_size, w=block_size).to(device="cuda")
    return sparsity_mask, block_sparsity_mask
    
    
def flat_sparsity_mask_to_3d_sparsity_mask(
    flat_sparsity_mask: torch.tensor,
    block_size: int
):
    # flat_sparsity_mask is a 2D tensor of shape (M, N)
    # transform it to sparsity_mask: a 3D tensor of shape (M_blk * N_blk, block_size, block_size),
    # where M_blk = M // block_size, N_blk = N // block_size
    M, N = flat_sparsity_mask.shape
    M_blk, N_blk = M // block_size, N // block_size
    sparsity_mask = rearrange(flat_sparsity_mask,
                              "(m_b b_m) (n_b b_n) -> (m_b n_b) b_m b_n",
                                m_b=M_blk, n_b=N_blk, b_m=block_size, b_n=block_size)
    return sparsity_mask
    


def sparsity_mask_to_block_sparsity_mask(
    sparsity_mask: torch.tensor, 
    M: int,
    N: int,
    block_size: int
):
    M_blk = M // block_size
    N_blk = N // block_size
    # sparsity mask is a 3D tensor of shape (M_blk * N_blk, block_size, block_size)
    # each block is a boolean 2D tensor of shape (block_size, block_size) of eitehr all True or all False
    
    # convert it to block_sparsity_mask of shape (M_blk, N_blk), where each element is a single boolean value
    # indicating whether the block is all True or all False
    # Reshape the sparsity mask into shape (M_blk, N_blk, block_size, block_size)
    # sparsity_mask = sparsity_mask.view(M_blk, block_size, N_blk, block_size)

    # Check if each block is entirely True (1) or not
    block_sparsity_mask = sparsity_mask.all(dim=(1, 2))  # Reduce along block_size dimensions
    # print("\nblock sparsity mask shape: ", block_sparsity_mask.shape)
    # print(f"\nsparsity mask shape: {sparsity_mask.shape}")
    block_sparsity_mask = block_sparsity_mask.view(M_blk, N_blk)

    # check if sparsity mask has the same number of nonzeros as the block sparsity mask
    assert(sparsity_mask.sum() == block_size * block_size * block_sparsity_mask.sum(), "Number of nonzeros in sparsity mask and block sparsity mask do not match")
    return block_sparsity_mask



@triton.jit
def tanh(x):
    # Tanh is just a scaled sigmoid
    return 2 * tl.sigmoid(2 * x) - 1


_kAlpha: tl.constexpr = 0.7978845608


# from xformers impl.
@triton.jit
def gelu(x):
    """
    GeLU_ activation - Gaussian error linear unit

    .. _GeLU: https://arxiv.org/pdf/1606.08415.pdf
    """
    return 0.5 * x * (1 + tanh(_kAlpha * (x + 0.044715 * x * x * x)))


def get_autotune_BCSC_config():
    return [
        triton.Config({"blk_M": 64, "GROUP_SIZE_M": 4}, num_stages=3, num_warps=4),
        triton.Config({"blk_M": 128, "GROUP_SIZE_M": 4}, num_stages=2, num_warps=4),
        triton.Config({"blk_M": 128, "GROUP_SIZE_M": 4}, num_stages=3, num_warps=4),
        triton.Config({"blk_M": 128, "GROUP_SIZE_M": 4}, num_stages=4, num_warps=4),
        triton.Config({"blk_M": 128, "GROUP_SIZE_M": 4}, num_stages=4, num_warps=4),
        triton.Config({"blk_M": 128, "GROUP_SIZE_M": 4}, num_stages=4, num_warps=4),
        triton.Config({"blk_M": 128, "GROUP_SIZE_M": 2}, num_stages=3, num_warps=4),
        triton.Config({"blk_M": 128, "GROUP_SIZE_M": 2}, num_stages=4, num_warps=4),
        triton.Config({"blk_M": 128, "GROUP_SIZE_M": 2}, num_stages=4, num_warps=4),
        triton.Config({"blk_M": 128, "GROUP_SIZE_M": 2}, num_stages=4, num_warps=4),
        triton.Config({"blk_M": 256, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
        # # triton.Config({"blk_M": 16, "GROUP_SIZE_M": 1}, num_stages=2, num_warps=1),
        # #
        # triton.Config({"blk_M": 128, "GROUP_SIZE_M": 8}, num_stages=2, num_warps=4),
        triton.Config({"blk_M": 128, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
        triton.Config({"blk_M": 128, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
        #
        # triton.Config({"blk_M": 128, "GROUP_SIZE_M": 8}, num_stages=2, num_warps=8),
        triton.Config({"blk_M": 128, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"blk_M": 128, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=8),
        #
        #
        # triton.Config({"blk_M": 128, "GROUP_SIZE_M": 4}, num_stages=2, num_warps=4),
        triton.Config({"blk_M": 128, "GROUP_SIZE_M": 4}, num_stages=3, num_warps=4),
        triton.Config({"blk_M": 128, "GROUP_SIZE_M": 4}, num_stages=4, num_warps=4),
        #
        # triton.Config({"blk_M": 128, "GROUP_SIZE_M": 4}, num_stages=2, num_warps=8),
        triton.Config({"blk_M": 128, "GROUP_SIZE_M": 4}, num_stages=3, num_warps=8),
        triton.Config({"blk_M": 128, "GROUP_SIZE_M": 4}, num_stages=4, num_warps=8),
        #
        #
        # triton.Config({"blk_M": 128, "GROUP_SIZE_M": 2}, num_stages=2, num_warps=4),
        triton.Config({"blk_M": 128, "GROUP_SIZE_M": 2}, num_stages=3, num_warps=4),
        triton.Config({"blk_M": 128, "GROUP_SIZE_M": 2}, num_stages=4, num_warps=4),
        #
        # triton.Config({"blk_M": 256, "GROUP_SIZE_M": 8}, num_stages=2, num_warps=4),
        triton.Config({"blk_M": 256, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
        triton.Config({"blk_M": 256, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
        #
        # triton.Config({"blk_M": 256, "GROUP_SIZE_M": 8}, num_stages=2, num_warps=8),
        triton.Config({"blk_M": 256, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"blk_M": 256, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=8),
        #
        #
        # triton.Config({"blk_M": 256, "GROUP_SIZE_M": 4}, num_stages=2, num_warps=4),
        triton.Config({"blk_M": 256, "GROUP_SIZE_M": 4}, num_stages=3, num_warps=4),
        triton.Config({"blk_M": 256, "GROUP_SIZE_M": 4}, num_stages=4, num_warps=4),
        #
        # triton.Config({"blk_M": 256, "GROUP_SIZE_M": 4}, num_stages=2, num_warps=8),
        triton.Config({"blk_M": 256, "GROUP_SIZE_M": 4}, num_stages=3, num_warps=8),
        triton.Config({"blk_M": 256, "GROUP_SIZE_M": 4}, num_stages=4, num_warps=8),
        #
        #
        # triton.Config({"blk_M": 256, "GROUP_SIZE_M": 2}, num_stages=2, num_warps=4),
        triton.Config({"blk_M": 256, "GROUP_SIZE_M": 2}, num_stages=3, num_warps=4),
        triton.Config({"blk_M": 256, "GROUP_SIZE_M": 2}, num_stages=4, num_warps=4),
        #
        # triton.Config({"blk_M": 256, "GROUP_SIZE_M": 2}, num_stages=2, num_warps=8),
        triton.Config({"blk_M": 256, "GROUP_SIZE_M": 2}, num_stages=3, num_warps=8),
        triton.Config({"blk_M": 256, "GROUP_SIZE_M": 2}, num_stages=4, num_warps=8),
    ]
    
    


def get_cuda_autotune_BCSC_config_debug():
    return [
        triton.Config({"blk_M": 16, "blk_K_inner": 16, "GROUP_SIZE_M": 1}, num_stages=1, num_warps=1),
    ]


def blk_M_prune(configs, *args, **kwargs):
    """
    Prunes configs that don't meet our criteria.
    Args:
        configs: List of triton.Config objects
        *args: Variable positional arguments from autotuner
        **kwargs: Variable keyword arguments from autotuner
    Returns:
        List of valid configs
    """
    # Extract M, N, K from kwargs
    M = kwargs.get("M", 0)
    blk_K = kwargs.get("blk_N", 0)


    valid_configs = []
    for config in configs:
        block_m = config.kwargs["blk_M"]
        # blk_K_inner = config.kwargs["blk_K_inner"]
        # num_stages = config.kwargs["num_stages"]
        # num_warps = config.kwargs["num_warps"]

        # Skip configs where block size is too big...
        if block_m > M:
            continue
        
        # ...or too small
        if M > 64 and block_m < 64:
            continue     

        # keep blk_M *  block_m * num_stages * num_warps < 98,304      
        if block_m * blk_K * config.num_stages * config.num_warps > 2*98304:
            continue    

        valid_configs.append(config)

    return valid_configs


# @triton.autotune(configs=get_autotune_BCSC_config(), 
#                 key=["M", "N", "K", "blk_N", "rho"],
#                 prune_configs_by={"early_config_prune": blk_M_prune},
#                 )
# # @triton.autotune(configs=get_cuda_autotune_BCSC_config_debug(), 
# #                  key=["M", "N", "K"],
# #                 # prune_configs_by={"early_config_prune": blk_M_prune},
# #                 )
@triton.jit
def BCSC_SpMM_kernel(
    blk_col_ptr,
    blk_row_idx,
    blk_vals,
    X,
    Y,
    M: int,
    N: int,
    stride_xbatch: int,
    stride_xm: int,
    stride_xk: int,
    stride_ybatch: int,
    stride_ym: int,
    stride_yn: int,
    # meta parameters
    blk_M: tl.constexpr,
    blk_N: tl.constexpr,
    blk_K: tl.constexpr,
    max_num_blocks: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    ACTIVATION: tl.constexpr,
    return_fp32: tl.constexpr,
):
    # return
    b_pid = tl.program_id(axis=0)
    pid = tl.program_id(axis=1)
    num_pid_m = tl.cdiv(M, blk_M)
    num_pid_n = tl.cdiv(N, blk_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    blk_stride = blk_K * blk_N
    X = X + b_pid * stride_xbatch
    Y = Y + b_pid * stride_ybatch
    blk_col_ptr_val = tl.load(blk_col_ptr + pid_n)
    blk_col_ptr_val_next = tl.load(blk_col_ptr + pid_n + 1)
    blk_row_idx = blk_row_idx + blk_col_ptr_val
    blk_vals = blk_vals + blk_col_ptr_val * blk_stride
    num_blocks = blk_col_ptr_val_next - blk_col_ptr_val
    offs_Xm = (pid_m * blk_M + tl.arange(0, blk_M)) % M
    offs_k = tl.arange(0, blk_K)
    block_vals_ptrs = (
        blk_vals
        + tl.arange(0, blk_K)[:, None] * blk_N
        + tl.arange(0, blk_N)[None, :]
    )
    X_ptrs_base = X + (offs_k[None, :] * stride_xk + offs_Xm[:, None] * stride_xm)

    num_blocks_pow_2: tl.constexpr = triton.next_power_of_2(max_num_blocks)
    idx = tl.arange(0, num_blocks_pow_2)
    mask = idx < num_blocks  
    blk_rowidx_shared = tl.where(mask, tl.load(blk_row_idx + idx), 0)
    accumulator = tl.zeros((blk_M, blk_N), dtype=tl.float32)

    for k in range(num_blocks):
        row_idx = tl.load(blk_row_idx + k)
        # move X_ptrs to the correct block
        X_ptrs = X_ptrs_base + row_idx * blk_K * stride_xk

        # load BCSR block
        W_block = tl.load(block_vals_ptrs + k * blk_stride)
        x = tl.load(X_ptrs)

        accumulator = tl.dot(x, W_block, accumulator) 
        blk_vals += blk_M * blk_stride

    if ACTIVATION == "gelu":
        accumulator = gelu(accumulator)
    if return_fp32:
        y =accumulator
    else:
        y = accumulator.to(tl.bfloat16)

    offs_ym = pid_m * blk_M + tl.arange(0, blk_M)
    offs_yn = pid_n * blk_N + tl.arange(0, blk_N)
    Y_ptrs = Y + stride_ym * offs_ym[:, None] + stride_yn * offs_yn[None, :]
    c_mask = (offs_ym[:, None] < M) & (offs_yn[None, :] < N)
    tl.store(Y_ptrs, y, mask=c_mask)


  
def BCSC_SpMM(X: torch.tensor, W_bcsc: torch.sparse_bsc_tensor, 
              blk_M: int,
              N: int = None, 
              activation="",
              batch_dim_first = True,
              return_fp32 = False,
              ):    
    # return X
    blk_col_ptr = W_bcsc.ccol_indices()
    blk_row_idx = W_bcsc.row_indices()
    # if values is a method, then call values()
    if callable(W_bcsc.values):
        blk_vals = W_bcsc.values()
    else:
        blk_vals = W_bcsc.values
    if len(X.shape) == 2:
        # if there is no batch dimension, add one
        X = X.unsqueeze(0)
        
    blk_K, blk_N = blk_vals.shape[1], blk_vals.shape[2]
    # Allocates output.
    if return_fp32:
        ret_dtype = torch.float32
    else:
        ret_dtype = X.dtype


    # # ---------------------
    # # --- DEBUG ONLY ------
    # # ---------------------
    # bcsc_nnz = W_bcsc.values().shape[0]
    # single_block = W_bcsc.values()[0]
    # total_num_blocks = X.shape[2] * N // single_block.shape[0] // single_block.shape[1]
    # bcsc_density = bcsc_nnz / total_num_blocks
    # print(f" W_bcsc.values().shape: {W_bcsc.values().shape}, single block shape: {single_block.shape}")
    # print(f"X.shape: {X.shape}, blk_K: {single_block.shape[0]}, blk_N: {single_block.shape[1]}, bcsc parameters: nnz: {bcsc_nnz}, density: {bcsc_density}")    
    # exit()
    # # -------------------------
    # # --- END OF DEBUG ONLY ---
    # # -------------------------

    if batch_dim_first:
        B, M, K = X.shape
        Y = torch.empty((B, M, N), device=X.device, dtype=ret_dtype)
        stride_xbatch = X.stride(0)
        stride_xm = X.stride(1)
        stride_xk = X.stride(2)

        stride_ybatch = Y.stride(0)
        stride_ym = Y.stride(1)
        stride_yn = Y.stride(2)
    else:
        M, B, K = X.shape
        Y = torch.empty((M, B, N), device=X.device, dtype=ret_dtype)
        stride_xbatch = X.stride(1)
        stride_xm = X.stride(0)
        stride_xk = X.stride(2)

        stride_ybatch = Y.stride(1)
        stride_ym = Y.stride(0)
        stride_yn = Y.stride(2)

    grid = (B, triton.cdiv(N, blk_N) * triton.cdiv(M, blk_M))       

    # print parameters
    # print(f"blk_M: {blk_M}, blk_N: {blk_N}, blk_K: {blk_K}, M: {M}, N: {N}, K: {K}")
    # exit()

    BCSC_SpMM_kernel[grid](
        blk_col_ptr=blk_col_ptr,
        blk_row_idx=blk_row_idx,
        blk_vals=blk_vals,
        X=X,
        Y=Y,  
        M=M,
        N=N,
        stride_xbatch=stride_xbatch,
        stride_xm=stride_xm,
        stride_xk=stride_xk,
        stride_ybatch=stride_ybatch,
        stride_ym=stride_ym,
        stride_yn=stride_yn,  #
        blk_N=blk_N,
        blk_K=blk_K,
        max_num_blocks=K // blk_K,
        ACTIVATION=activation,
        return_fp32=return_fp32,
        # # !!! HARDCODED performance hyperparameters !!!
        blk_M=blk_M,
        GROUP_SIZE_M=1,
    )
    return Y