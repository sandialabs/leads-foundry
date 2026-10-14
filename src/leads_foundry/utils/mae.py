import torch
from typing import Tuple
from lightly.models import utils as lightly_utils
import numpy as np


def revin_normalize(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-instance normalization by mean and std (RevIN).

    Returns the normalized tensor along with per-instance mean and std
    for later denormalization via: x_orig = x_norm * std + mean.
    """
    mean = x.mean(dim=(-2, -1), keepdim=True)
    std = x.std(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    return (x - mean) / std, mean, std


def priority_masking(
    images: torch.Tensor, patch_size: int, mask_ratio: float, no_priority: bool = True
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Perform priority masking based on the standard deviation of patches.

    Args:
        images (torch.Tensor): The input images of shape [batch_size, channels, height, width].
        patch_size (int): The size of each patch.
        mask_ratio (float): The ratio of patches to mask.
        no_priority (bool): No priority masking! Default is to have the uniform

    Returns:
        torch.Tensor, torch.Tensor, torch.Tensor: The indices for encode, decode, and discard.
    """
    # Patchify the images
    patches = lightly_utils.patchify(
        images, patch_size
    )  # Shape: [batch_size, num_patches, patch_size, patch_size]

    # Compute the standard deviation of each patch
    std_devs = patches.view(patches.size(0), patches.size(1), -1).std(
        dim=2
    )  # Shape: [batch_size, num_patches]

    # Sort patch indices based on standard deviation
    sorted_indices = std_devs.argsort(
        dim=1, descending=True
    )  # Shape: [batch_size, num_patches]

    # Determine the number of patches to select based on mask ratio
    batch_size, num_patches = sorted_indices.shape
    total_select = int(num_patches * (1 - mask_ratio))
    total_select *= 2  # Choose twice as many patches for encode/decode

    if no_priority:
        n_enc = int(num_patches * (1 - mask_ratio))
        perm = torch.stack(
            [
                torch.randperm(num_patches, device=images.device)
                for _ in range(batch_size)
            ]
        )
        idx_encode = perm[:, :n_enc]
        idx_decode = perm[:, n_enc:]
        idx_discard = perm[:, :0]

    else:
        # print(f'Batch Size: {batch_size}\nNum Patches: {num_patches}\nTotal Select: {total_select}')
        # Compute the number of bins based on the mask ratio
        num_bins = int(np.ceil(1 / (1 - mask_ratio)))

        # Select patches from sorted indices. We prioritize selecting patches from high-std-dev bins
        bin_size = num_patches // num_bins
        idx_encode = []
        idx_decode = []
        idx_discard = []

        for b in range(batch_size):
            encode = []
            decode = []
            discard = []
            remaining_select = total_select

            for i in range(num_bins):
                start_idx = i * bin_size
                end_idx = (i + 1) * bin_size if i < num_bins - 1 else num_patches
                bin_indices = sorted_indices[b, start_idx:end_idx]

                # Shuffle the indices within the bin
                bin_indices = bin_indices[torch.randperm(len(bin_indices))]

                if i < num_bins - 1:
                    num_select = min(remaining_select // 2, len(bin_indices))
                else:
                    num_select = remaining_select  # Accumulate extra from the last bin

                encode.append(bin_indices[: num_select // 2])
                decode.append(bin_indices[num_select // 2 : num_select])
                discard.append(bin_indices[num_select:])
                remaining_select -= num_select

            idx_encode.append(torch.cat(encode))
            idx_decode.append(torch.cat(decode))
            idx_discard.append(torch.cat(discard))

        idx_encode = torch.stack(
            idx_encode
        )  # Shape: [batch_size, num_selected_patches // 2]
        idx_decode = torch.stack(
            idx_decode
        )  # Shape: [batch_size, num_selected_patches // 2]
        idx_discard = torch.stack(
            idx_discard
        )  # Shape: [batch_size, num_discarded_patches]

    return idx_encode, idx_decode, idx_discard


def uniform_masking(
    num_temporal: int,
    num_spatial: int,
    mask_ratio: float,
    batch_size: int,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Uniform random masking over the full (T', H', W') token grid.

    Each token ``(t, s)`` is independently eligible for masking, unlike tube
    masking where the same spatial positions are masked across all time steps.
    Useful when temporal diversity of the visible set matters more than keeping
    full-tube spatial context.

    Args:
        num_temporal: T' (number of temporal token positions).
        num_spatial: H' * W' (number of spatial token positions).
        mask_ratio: Fraction of *all* tokens to mask.
        batch_size: Number of samples (independent random masks per sample).
        device: Device for the returned index tensors.

    Returns:
        (idx_encode, idx_decode):
            idx_encode: (B, n_keep) indices of visible tokens.
            idx_decode: (B, N - n_keep) indices of masked tokens.
    """
    N = num_temporal * num_spatial
    n_keep = max(1, int(round(N * (1.0 - mask_ratio))))

    noise = torch.rand(batch_size, N, device=device)
    ids = noise.argsort(dim=1)  # (B, N)
    idx_encode = ids[:, :n_keep]
    idx_decode = ids[:, n_keep:]

    return idx_encode.long(), idx_decode.long()


def tube_masking(
    num_temporal: int,
    num_spatial: int,
    mask_ratio: float,
    batch_size: int,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    VideoMAE-style **tube** masking over a (T', H', W') token grid.

    The same set of spatial positions is masked across *all* temporal positions
    (a "tube"), which is the standard high-ratio masking used in VideoMAE.

    Token ordering is assumed temporal-major: flattened index of token
    ``(t, s)`` is ``t * num_spatial + s`` where ``s`` ranges over the flattened
    ``H' * W'`` spatial grid.  This matches :class:`VideoViTBackbone`, whose
    Conv3d output ``(B, D, T', H', W')`` is flattened as ``flatten(2)``.

    TODO: like Elise said, we might have to do uniform in time
    TODO: double check that it's masking correct in conjection with the Video VIT

    Args:
        num_temporal: T' (number of temporal token positions).
        num_spatial: H' * W' (number of spatial token positions).
        mask_ratio: Fraction of *spatial* tubes to mask.
        batch_size: Number of samples (independent random masks per sample).
        device: Device for the returned index tensors.

    Returns:
        (idx_encode, idx_decode):
            idx_encode: (B, T' * n_keep) indices of visible tokens.
            idx_decode: (B, T' * (S - n_keep)) indices of masked tokens.
    """
    S = num_spatial
    n_keep = max(1, int(round(S * (1.0 - mask_ratio))))

    # Random per-sample ranking of spatial positions; keep the first n_keep.
    noise = torch.rand(batch_size, S, device=device)
    ids = noise.argsort(dim=1)  # (B, S)
    keep_spatial = ids[:, :n_keep]  # (B, n_keep)
    mask_spatial = ids[:, n_keep:]  # (B, S - n_keep)

    # Broadcast spatial indices across every temporal slice: t * S + s.
    temporal_offset = (
        torch.arange(num_temporal, device=device).view(1, num_temporal, 1) * S
    )
    idx_encode = (keep_spatial.unsqueeze(1) + temporal_offset).reshape(batch_size, -1)
    idx_decode = (mask_spatial.unsqueeze(1) + temporal_offset).reshape(batch_size, -1)

    return idx_encode.long(), idx_decode.long()


def _flatten_spatial_dimensions(x: torch.Tensor, spatial_dims: int = 2) -> torch.Tensor:
    shape = list(x.shape)
    numel = 1
    for s in shape[-spatial_dims:]:
        numel *= s
    flat_shape = shape[:-spatial_dims] + [numel]
    # reshape, not view: a volume that has been permuted upstream need not be
    # contiguous. Identical result for contiguous input.
    flat_x = x.reshape(flat_shape)
    return flat_x


def iqr_normalization(x: torch.Tensor, clamp_iqr: float = 10.0, spatial_dims: int = 2):
    """Normalizes x by its Inter-Quartile Range (IQR)

    Subtract the median, scale the result by the IQR.

    x should have dimensions *, then ``spatial_dims`` spatial axes as the last
    dims: ``*, H, W`` for 2D (the default) or ``*, D, H, W`` for volumes. The
    statistics are pooled over exactly those trailing axes, so passing a volume
    with the 2D default would normalize each depth slice separately.
    """

    q = torch.tensor([0.25, 0.5, 0.75], device=(x.device))

    flat_x = _flatten_spatial_dimensions(x, spatial_dims)

    # Torch.quantile fails for > 16mil elements, so let's downsample until it fits
    flat_x_quant = flat_x
    while flat_x_quant.size(-1) > 16e6:
        flat_x_quant = flat_x_quant[..., ::2]

    quantiles = flat_x_quant.quantile(q, dim=-1, keepdim=True)
    q1, median, q3 = quantiles[0], quantiles[1], quantiles[2]
    iqr = q3 - q1

    # Avoid division by zero
    iqr[iqr == 0] = 1

    # Normalize by subtracting median and diving by IQR
    normed_x = (flat_x - median) / iqr
    normed_x = torch.clamp(normed_x, min=-clamp_iqr, max=clamp_iqr)
    return normed_x.reshape(x.size())


def iqr_with_rolloff(x: torch.Tensor, rolloff_iqr: float = 10.0, spatial_dims: int = 2):
    """Normalizes x by its Inter-Quartile Range (IQR), then compresses
    large IQR values with a log2 rolloff

    ``spatial_dims`` selects how many trailing axes the IQR is pooled over
    (2 for images, 3 for volumes).
    """
    # First normalize wrt to median
    iqr_frame = iqr_normalization(x, clamp_iqr=float("inf"), spatial_dims=spatial_dims)

    # Apply symmetric piecewise rolloff to iqr_frame:
    #   y = sign(x) * |x|                                  if |x| <= rolloff_iqr
    #   y = sign(x) * (rolloff_iqr + log2(|x|/rolloff_iqr)) if |x| > rolloff_iqr
    # This keeps small values linear and compresses large-magnitude values logarithmically.
    abs_frame = torch.abs(iqr_frame)
    sign_frame = torch.sign(iqr_frame)

    linear_mask = abs_frame <= rolloff_iqr

    # TODO: it'll be interesting to see where the linear_mask is true...
    linear_frame = abs_frame
    rolloff_frame = rolloff_iqr + torch.log2(abs_frame / rolloff_iqr)

    result = torch.where(linear_mask, linear_frame, rolloff_frame)

    result *= sign_frame

    return result
