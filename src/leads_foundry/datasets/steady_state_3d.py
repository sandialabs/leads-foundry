"""
On-the-fly 3D manufactured-solution data for  -Delta u + u^3 = f  on [-pi, pi]^3
with homogeneous Dirichlet boundary conditions.

The 3D analogue of ``datasets/allen_cahn_data.py``, but nothing is read from disk.
Each sample is fully determined by 8 random coefficients, so storing the fields
would be ~500,000x redundant: 16.4 MiB/sample at 128^3, i.e. ~1.6 TiB for the
100k samples the 2D experiment used. Instead the fields are evaluated from their
closed form every step.

The trick that makes this affordable is dispatching ``sympy.lambdify`` to torch
ops (``_TORCH_MODULES`` below) so the same expression the 2D generator evaluates
with numpy runs on the GPU instead:

    numpy, 1 core, 128^3      12,500 ms/sample
    torch on A100, 128^3           6.8 ms/sample batched (148/s)
    torch on A100,  64^3           0.81 ms/sample batched (1231/s)

Work is split by where it is cheap: the ``Dataset`` yields only the coefficient
vector (8 floats, instant, CPU) and ``on_after_batch_transfer`` expands it into
fields on-device. Generating inside ``__getitem__`` would be wrong twice over --
12.5 s/sample on CPU, and CUDA in forked dataloader workers needs num_workers=0
or a spawn context.

Grid and BC conventions match the sibling 3D generators in
``data/3d-{helmholtz,stokes}``:
``linspace(-pi, pi, N)`` with ``indexing="ij"``, and Dirichlet values enforced
analytically by the boundary factor ``(pi^2-x^2)(pi^2-y^2)(pi^2-z^2)/pi^6``
(exact to 3e-15 on all six faces, so there is no ``u_bc`` field to carry).

Batch contract matches ``ACDataModule`` so ``ACFinetune`` needs no changes:
``{"forcing": (B,1,N,N,N), "solution": (B,1,N,N,N)}``, float32. ``"clip"`` is
added as an alias of ``"forcing"`` (same tensor, not a copy) so ``VideoMAETask``
can pretrain on the forcing without a new task class.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import sympy as sy
import torch
from lightning.pytorch import LightningDataModule
from lightning.pytorch.utilities import rank_zero_warn
from torch.utils.data import DataLoader, Dataset

# sympy emits calls like ``sin(x)``; without this mapping lambdify resolves them
# to numpy, which raises "can't convert cuda:0 device type tensor to numpy" the
# moment the grid lives on a GPU. Listing torch first shadows the numpy fallback.
_TORCH_MODULES = [
    {
        "sin": torch.sin,
        "cos": torch.cos,
        "tan": torch.tan,
        "exp": torch.exp,
        "tanh": torch.tanh,
        "sqrt": torch.sqrt,
        "log": torch.log,
    },
    "numpy",
]

NUM_COEFFS = 8


class Manufactured3D:
    """Closed-form solution/forcing pairs for -Delta u + u^3 = f on [-pi, pi]^3.

    Builds ``u`` symbolically for the requested family, sets
    ``f = -(u_xx + u_yy + u_zz) + u^3``, and lambdifies both to callables that
    dispatch to torch ops. The symbolic differentiation is the expensive part
    (~1 s in 3D), so construct this once and reuse it -- never per batch.

    Families mirror the 2D generator
    (``data/steady-state/gen_data_wds.py``):

    ``sincos``
        In-distribution. Products of sines/cosines with quadratic and cubic
        arguments; the ``x**3``-style arguments are what put high-frequency
        content near the domain corners and set the finite-difference floor.
        Coefficients 5-8 are random phases (linear term) and centre shifts
        (quadratic/cubic terms): without them every factor has definite parity
        about the origin, so each term is even or odd per axis and the fields
        visibly mirror across the midplanes.
    ``poly``
        OOD. ``tanh`` of an asymmetric mixed polynomial, bounded to avoid
        blow-up. Coefficients 5-8 add even-parity terms (pair products and a
        constant); the original polynomial was entirely odd under point
        reflection, making ``u(-x,-y,-z) = -u(x,y,z)`` exactly.
    ``radial``
        OOD. A radial ``tanh`` interface plus a Gaussian bump in ``r^2``,
        centred at a random offset (coefficients 5-7) rather than the origin.

    Usable on CPU (for tests) and GPU (for training); the device is taken from
    the coefficient tensor passed to :meth:`__call__`.
    """

    FAMILIES = ("sincos", "poly", "radial")

    def __init__(self, family: str = "sincos"):
        if family not in self.FAMILIES:
            raise ValueError(f"family must be one of {self.FAMILIES}, got {family!r}")
        self.family = family

        x, y, z = sy.symbols("x y z")
        c1, c2, c3, c4, c5, c6, c7, c8 = sy.symbols("c1 c2 c3 c4 c5 c6 c7 c8")

        if family == "sincos":
            # Phases on the linear term and centre shifts on the quadratic/cubic
            # terms: sin(c*pi*x) is odd and cos(c*pi*x^2) / sin(c*x^3) have
            # definite parity about x=0, so without these every term mirrors
            # across the midplanes. A generic phase/shift has no parity at all.
            u_int = (
                sy.sin(c1 * sy.pi * x + sy.pi * c5)
                * sy.sin(c2 * sy.pi * y + sy.pi * c6)
                * sy.sin(c3 * sy.pi * z + sy.pi * c7)
                + sy.cos(c2 * sy.pi * (x - c6) ** 2)
                * sy.cos(c3 * sy.pi * (y - c7) ** 2)
                * sy.cos(c4 * sy.pi * (z - c8) ** 2)
                + sy.sin(c3 * (x - c7) ** 3)
                * sy.cos(c4 * (y - c8) ** 3)
                * sy.sin(c1 * (z - c5) ** 3)
            )
        elif family == "poly":
            # Asymmetric in every axis pair so the family is not symmetric under
            # coordinate permutation; tanh keeps it bounded. The c1-c4 terms are
            # all odd under (x,y,z) -> (-x,-y,-z), so the even pair products and
            # constant (c5-c8) are what break the exact point antisymmetry.
            poly = (
                c1 * x**2 * y
                + c2 * y**2 * z
                + c3 * z**2 * x
                + c4 * (x**3 + y**3 + z**3) / 3
                + 0.2 * x * y * z
                + c5 * x * y
                + c6 * y * z
                + c7 * z * x
                + c8
            )
            u_int = 2.5 * sy.tanh(poly)
        else:  # radial
            # Off-centre radius so the field is not spherically symmetric about
            # the origin (c8 is unused).
            r2 = (x - c5) ** 2 + (y - c6) ** 2 + (z - c7) ** 2
            u_int = c1 * sy.tanh(0.3 * (r2 - c2)) + c3 * sy.exp(-0.5 * c4 * r2)

        # Homogeneous Dirichlet BC enforced analytically, not penalised: this
        # factor vanishes on all six faces, so u is exactly 0 there.
        bc_mask = (sy.pi**2 - x**2) * (sy.pi**2 - y**2) * (sy.pi**2 - z**2) / sy.pi**6
        u = bc_mask * u_int
        f = -(u.diff(x, 2) + u.diff(y, 2) + u.diff(z, 2)) + u**3

        args = [x, y, z, c1, c2, c3, c4, c5, c6, c7, c8]
        self._u_func = sy.lambdify(args, u, modules=_TORCH_MODULES)
        self._f_func = sy.lambdify(args, f, modules=_TORCH_MODULES)

        # Grids are reused across batches; keyed by (N, device, dtype).
        self._grids: Dict[Tuple[int, str, torch.dtype], Tuple[torch.Tensor, ...]] = {}

    def sample_coeffs(self, rng: np.random.Generator) -> np.ndarray:
        """Draw one coefficient vector from this family's prior."""
        if self.family == "sincos":
            return np.concatenate(
                [
                    rng.uniform(0.0, 1.0, size=4),  # frequencies
                    rng.uniform(-1.0, 1.0, size=4),  # phases / centre shifts
                ]
            )
        if self.family == "poly":
            return rng.uniform(-0.5, 0.5, size=NUM_COEFFS)
        return np.concatenate(
            [
                [
                    rng.uniform(-0.8, 0.8),  # interface amplitude
                    rng.uniform(0.5, 4.0),  # interface radius^2
                    rng.uniform(-0.3, 0.3),  # bump amplitude
                    rng.uniform(0.5, 2.0),  # bump width
                ],
                rng.uniform(-1.0, 1.0, size=4),  # centre offset (last is unused)
            ]
        )

    def _grid(
        self, grid_size: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (grid_size, str(device), dtype)
        if key not in self._grids:
            v = torch.linspace(-np.pi, np.pi, grid_size, device=device, dtype=dtype)
            X, Y, Z = torch.meshgrid(v, v, v, indexing="ij")
            # Leading singleton broadcasts against the batch dim of the coeffs.
            self._grids[key] = (X[None], Y[None], Z[None])
        return self._grids[key]

    def __call__(
        self,
        coeffs: torch.Tensor,
        grid_size: int,
        want_solution: bool = True,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        """Evaluate a whole batch of samples at once.

        Batching is what buys the throughput -- a single sample is kernel-launch
        bound (8.7 ms at both 64^3 and 128^3), while B=16 reaches 0.81 ms/sample
        at 64^3 and 6.8 ms/sample at 128^3.

        Args:
            coeffs: ``(B, 4)`` coefficients, on the device the fields should be
                built on.
            grid_size: Points per axis, ``N``.
            want_solution: If False, skip evaluating ``u`` and return None for it.

        Returns:
            ``(u, f)``, each ``(B, 1, N, N, N)`` (``u`` is None if not wanted).
        """
        if coeffs.ndim != 2 or coeffs.shape[1] != NUM_COEFFS:
            raise ValueError(
                f"expected coeffs of shape (B, {NUM_COEFFS}), got {tuple(coeffs.shape)}"
            )
        X, Y, Z = self._grid(grid_size, coeffs.device, coeffs.dtype)
        # (B,) -> (B,1,1,1) so each coefficient broadcasts over the volume.
        cs = [coeffs[:, k].view(-1, 1, 1, 1) for k in range(NUM_COEFFS)]

        f = self._f_func(X, Y, Z, *cs).unsqueeze(1)
        u = self._u_func(X, Y, Z, *cs).unsqueeze(1) if want_solution else None
        return u, f


class _CoeffDataset(Dataset):
    """Yields coefficient vectors only; the fields are built on-device later.

    Map-style rather than streaming so Lightning's automatic
    ``DistributedSampler`` hands each DDP rank a disjoint set of indices. Since
    coefficients are a pure function of ``(seed, split, idx)``, a run is exactly
    reproducible and ranks never duplicate samples -- both of which the
    WebDataset ``split_by_node`` path this replaces only approximated.
    """

    def __init__(
        self,
        generator: Manufactured3D,
        num_samples: int,
        seed: int,
        split_id: int,
    ):
        """
        Args:
            generator: Provides the per-family coefficient prior.
            num_samples: Virtual epoch length (no file count to derive it from).
            seed: Base seed; identical seeds reproduce identical coefficients.
            split_id: Namespaces train/val/test so their streams cannot collide.
        """
        self.generator = generator
        self.num_samples = num_samples
        self.seed = seed
        self.split_id = split_id

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Seeding from the (seed, split, idx) tuple rather than seed+idx: the
        # SeedSequence spawn keeps neighbouring indices decorrelated.
        rng = np.random.default_rng([self.seed, self.split_id, idx])
        coeffs = self.generator.sample_coeffs(rng)
        return {"coeffs": torch.from_numpy(coeffs).float()}


class SteadyState3DDataModule(LightningDataModule):
    """On-the-fly 3D data for -Delta u + u^3 = f, with no disk footprint.

    Drop-in replacement for ``ACDataModule`` in the three-phase configs. Emits
    the same ``{"forcing", "solution"}`` dict that ``ACFinetune`` expects, plus a
    ``"clip"`` alias for ``VideoMAETask``.

    Resolution note: ``grid_size=128`` matches the 2D runs' finite-difference
    floor (analytic ``f`` vs a 7-point Laplacian of ``u`` disagree by 3.9% at
    128^3, and ``h`` is identical for 128 points in 2D and 3D). 64^3 triples that
    floor to 12.4%, which would make phase-3 physics losses incomparable to the
    2D baseline -- prefer 128^3 unless you are iterating.
    """

    def __init__(
        self,
        grid_size: int = 128,
        family: str = "sincos",
        batch_size: int = 4,
        num_train_samples: int = 100_000,
        num_val_samples: int = 256,
        num_workers: int = 0,
        seed: int = 42,
        skip_solution: bool = False,
    ):
        """
        Args:
            grid_size: Points per axis. Fields are ``(B, 1, N, N, N)``.
            family: One of :attr:`Manufactured3D.FAMILIES`. Use ``"sincos"`` for
                phases 1-2 and ``"poly"``/``"radial"`` for the OOD phase 3.
            batch_size: Keep small in 3D -- the decoder's full-resolution stage
                dominates memory (~1.5-2 GiB/sample at 128^3 with
                ``decoder_channels=[256,128,64,32]``).
            num_train_samples: Virtual epoch length. Training is driven by
                ``trainer.max_steps`` in every three-phase config, so this only
                needs to exceed the steps consumed.
            num_val_samples: Coefficients are drawn from a stream disjoint from
                train, so validation samples are never seen during training.
            num_workers: Workers only ferry 8 floats per sample, so 0 is usually
                fastest. Generation happens on-device, not in workers.
            seed: Base seed for coefficient generation.
            skip_solution: Skip evaluating ``u``, emitting only
                ``forcing``/``clip``. Valid for phase-1 MAE pretraining, which
                never reads ``solution``. Phases 2-3 need it (phase 3 uses it for
                the ``*_true`` discretization-baseline metrics), and will fail
                loudly with a KeyError rather than train against a fake target.
        """
        super().__init__()
        self.save_hyperparameters()
        if family not in Manufactured3D.FAMILIES:
            raise ValueError(
                f"family must be one of {Manufactured3D.FAMILIES}, got {family!r}"
            )
        self.grid_size = grid_size
        self.family = family
        self.batch_size = batch_size
        self.num_train_samples = num_train_samples
        self.num_val_samples = num_val_samples
        self.num_workers = num_workers
        self.seed = seed
        self.skip_solution = skip_solution
        self._generator: Optional[Manufactured3D] = None

    @property
    def generator(self) -> Manufactured3D:
        """The symbolic generator, built on first use.

        Lazy because the 3D symbolic differentiation costs ~1 s and because the
        lambdified closures are not picklable -- keeping them out of ``__init__``
        means a datamodule can be constructed (and moved between processes)
        without paying for or tripping over them.
        """
        if self._generator is None:
            self._generator = Manufactured3D(self.family)
        return self._generator

    def setup(self, stage: str = "") -> None:
        # Build the generator here so the symbolic cost is paid during setup
        # rather than inside the first training step.
        gen = self.generator
        self.train_set = _CoeffDataset(gen, self.num_train_samples, self.seed, 0)
        self.val_set = _CoeffDataset(gen, self.num_val_samples, self.seed, 1)
        self.test_set = _CoeffDataset(gen, self.num_val_samples, self.seed, 2)

        # Lightning does not warn about a val set that shards badly, so check it
        # here: a whole run can otherwise finish with no val metric at all.
        world_size = getattr(self.trainer, "world_size", 1) if self.trainer else 1
        if self.num_val_samples % world_size:
            rank_zero_warn(
                f"num_val_samples={self.num_val_samples} is not divisible by "
                f"world_size={world_size}; DistributedSampler will pad by "
                f"repeating samples, slightly skewing val metrics."
            )

    def _loader(self, dataset: Dataset, shuffle: bool, drop_last: bool) -> DataLoader:
        # Default collate is correct here: a dict of same-shaped tensors stacks
        # into {"coeffs": (B, NUM_COEFFS)}.
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            drop_last=drop_last,
            pin_memory=self.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader:
        # drop_last only on train, where it keeps the step count identical across
        # DDP ranks. On val it silently discards the whole set whenever
        # num_val_samples // world_size < batch_size.
        return self._loader(self.train_set, shuffle=True, drop_last=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_set, shuffle=False, drop_last=False)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.test_set, shuffle=False, drop_last=False)

    def on_after_batch_transfer(
        self, batch: Dict[str, Any], dataloader_idx: int = 0
    ) -> Dict[str, torch.Tensor]:
        """Expand coefficients into fields, on whatever device the batch landed on.

        This hook is the point of the whole module: it runs after the (tiny)
        coefficient batch has been moved to the GPU, so the expensive elementwise
        evaluation happens there instead of in a CPU worker.
        """
        coeffs = batch["coeffs"]
        u, f = self.generator(
            coeffs, self.grid_size, want_solution=not self.skip_solution
        )
        # "clip" aliases the same tensor rather than copying it, so VideoMAETask
        # (which reads batch["clip"]) costs nothing extra.
        out: Dict[str, torch.Tensor] = {"forcing": f, "clip": f}
        if u is not None:
            out["solution"] = u
        return out


class _MixedCoeffDataset(Dataset):
    """Coefficient stream drawing from several families.

    Same ``(seed, split_id, idx)`` purity as :class:`_CoeffDataset` -- the family is
    picked from the index too, so nothing depends on iteration order and DDP ranks
    stay disjoint.

    Args:
        generators: One :class:`Manufactured3D` per family; each supplies its own
            coefficient prior.
        num_samples: Virtual epoch length.
        seed: Base seed; identical seeds reproduce identical coefficients.
        split_id: Namespaces this stream so it cannot collide with another.
        fixed_family: If None the family cycles as ``idx % len(generators)``, giving
            an even mix. If set, every index uses that one family -- how the
            per-family validation streams are built.
    """

    def __init__(
        self,
        generators: List[Manufactured3D],
        num_samples: int,
        seed: int,
        split_id: int,
        fixed_family: Optional[int] = None,
    ):
        self.generators = generators
        self.num_samples = num_samples
        self.seed = seed
        self.split_id = split_id
        self.fixed_family = fixed_family

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        k = self.fixed_family
        if k is None:
            k = idx % len(self.generators)
        rng = np.random.default_rng([self.seed, self.split_id, idx])
        coeffs = self.generators[k].sample_coeffs(rng)
        return {
            "coeffs": torch.from_numpy(coeffs).float(),
            "family": torch.tensor(k, dtype=torch.long),
        }


class MixedSteadyState3DDataModule(SteadyState3DDataModule):
    """Several families in one stream, mixed *within* every batch.

    Each batch holds samples from every family rather than alternating whole batches
    between them. That is safe here because nothing in the phase-1 stack carries
    cross-sample state (the ViT backbone and ``VideoMAEHead`` are LayerNorm-only; the
    ``BatchNorm3d`` layers live in ``CNNSegmentationHead3D``, used by phases 2-3), and
    because ``IQRWithRolloff`` normalizes per instance -- which is what removes the
    ~6x forcing-scale gap between ``sincos`` (std ~18.6) and ``poly`` (std ~3.0), so
    the model sees a difference in structure rather than in scale. A dataset-wide
    :class:`~leads_foundry.utils.normalizer.StaticFieldNormalizer` would need its stats
    refitted for a mixture.

    Validation is split by family -- :meth:`val_dataloader` returns one loader each,
    so Lightning logs ``val_loss/dataloader_idx_k`` per family and each number stays
    comparable to that family's dedicated single-family run.
    """

    def __init__(
        self,
        families: Optional[List[str]] = None,
        grid_size: int = 128,
        batch_size: int = 4,
        num_train_samples: int = 100_000,
        num_val_samples: int = 256,
        num_workers: int = 0,
        seed: int = 42,
        skip_solution: bool = False,
    ):
        """
        Args:
            families: Families to mix, in the order their validation loaders are
                reported. Defaults to ``["sincos", "poly"]``. Equal proportions.
            (the rest match :class:`SteadyState3DDataModule`)
        """
        families = list(families) if families else ["sincos", "poly"]
        for fam in families:
            if fam not in Manufactured3D.FAMILIES:
                raise ValueError(
                    f"family must be one of {Manufactured3D.FAMILIES}, got {fam!r}"
                )
        # The parent needs a single family for its own bookkeeping; it is never used,
        # since every generator here comes from self.generators instead.
        super().__init__(
            grid_size=grid_size,
            family=families[0],
            batch_size=batch_size,
            num_train_samples=num_train_samples,
            num_val_samples=num_val_samples,
            num_workers=num_workers,
            seed=seed,
            skip_solution=skip_solution,
        )
        self.families = families
        self._generators: Optional[List[Manufactured3D]] = None
        # Re-run so `families` lands in hparams; the parent's call captured only its
        # own arguments.
        self.save_hyperparameters()

    @property
    def generators(self) -> List[Manufactured3D]:
        """One generator per family, built on first use.

        Lazy for the same reasons as the parent's ``generator``: the 3D symbolic
        differentiation is expensive and the lambdified closures are not picklable.
        """
        if self._generators is None:
            self._generators = [Manufactured3D(f) for f in self.families]
        return self._generators

    def setup(self, stage: str = "") -> None:
        gens = self.generators
        n = len(gens)
        # split_ids: train 0, val 1..n, test n+1..2n -- disjoint, so no two streams
        # ever draw the same coefficients.
        self.train_set = _MixedCoeffDataset(gens, self.num_train_samples, self.seed, 0)
        self.val_sets = [
            _MixedCoeffDataset(gens, self.num_val_samples, self.seed, 1 + k, k)
            for k in range(n)
        ]
        self.test_sets = [
            _MixedCoeffDataset(gens, self.num_val_samples, self.seed, 1 + n + k, k)
            for k in range(n)
        ]

        world_size = getattr(self.trainer, "world_size", 1) if self.trainer else 1
        if self.num_val_samples % world_size:
            rank_zero_warn(
                f"num_val_samples={self.num_val_samples} is not divisible by "
                f"world_size={world_size}; DistributedSampler will pad by "
                f"repeating samples, slightly skewing val metrics."
            )

    def val_dataloader(self) -> List[DataLoader]:
        return [self._loader(s, shuffle=False, drop_last=False) for s in self.val_sets]

    def test_dataloader(self) -> List[DataLoader]:
        return [self._loader(s, shuffle=False, drop_last=False) for s in self.test_sets]

    def on_after_batch_transfer(
        self, batch: Dict[str, Any], dataloader_idx: int = 0
    ) -> Dict[str, torch.Tensor]:
        """Expand coefficients per family, then reassemble one batch of fields.

        Each family's rows go through its own lambdified expression -- a batch cannot
        share one, since the closed form differs -- and are scattered back into their
        original positions. The family comes from the batch tag rather than
        ``dataloader_idx`` so this one hook serves the mixed training stream, the
        per-family validation loaders, and the manual call in
        :class:`~leads_foundry.callbacks.volume_mae_plot.VolumeMAEVisualizationCallback`.
        """
        coeffs, family = batch["coeffs"], batch["family"]
        B, N = coeffs.shape[0], self.grid_size

        f = coeffs.new_empty((B, 1, N, N, N))
        u = None if self.skip_solution else torch.empty_like(f)

        for k, gen in enumerate(self.generators):
            sel = family == k
            if not bool(sel.any()):
                continue
            u_k, f_k = gen(coeffs[sel], N, want_solution=not self.skip_solution)
            f[sel] = f_k
            if u is not None:
                u[sel] = u_k

        out: Dict[str, torch.Tensor] = {"forcing": f, "clip": f}
        if u is not None:
            out["solution"] = u
        return out
