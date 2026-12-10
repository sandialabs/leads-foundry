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
    images: torch.Tensor, patch_size: int, mask_ratio: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Perform priority masking based on the standard deviation of patches.

    Args:
        images (torch.Tensor): The input images of shape [batch_size, channels, height, width].
        patch_size (int): The size of each patch.
        mask_ratio (float): The ratio of patches to mask.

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
    idx_discard = torch.stack(idx_discard)  # Shape: [batch_size, num_discarded_patches]

    return idx_encode, idx_decode, idx_discard


def _flatten_spatial_dimensions(x: torch.Tensor) -> torch.Tensor:
    shape = list(x.shape)
    flat_shape = shape[:-2] + [shape[-1] * shape[-2]]
    flat_x = x.view(flat_shape)
    return flat_x


def iqr_normalization(x: torch.Tensor, clamp_iqr: float = 10.0):
    """Normalizes x by its Inter-Quartile Range (IQR)

    Subtract the median, scale the result by the IQR.

    x should have dimensions *, H, W. Two spatial dimensions as the last two.
    """

    q = torch.tensor([0.25, 0.5, 0.75], device=(x.device))

    flat_x = _flatten_spatial_dimensions(x)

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
    return normed_x.view(x.size())


def iqr_with_rolloff(x: torch.Tensor, rolloff_iqr: float = 10.0):
    """Normalizes x by its Inter-Quartile Range (IQR), then compresses
    large IQR values with a log2 rolloff
    """
    # First normalize wrt to median
    iqr_frame = iqr_normalization(x, clamp_iqr=float("inf"))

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
