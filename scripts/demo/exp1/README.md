# Showcase Documentation 

Our goals in this example is many fold:
1. Create and "pretrain" using masked autoencoding (MAE) techniques on Allen-Cahn data.
2. Compare the different losses between different order of magnitude volumes of pretraining and finetuning data. 
3. Introduce additional testing data.
4. Introduce Burger's to test if further pretraining can help. 

We recommend reading this side-by-side with code. 

# Datasets
## Allen-Cahn Dataset
We use a manufactured solution approach for generating training data for a 2D Allen-Cahn equation solver. 
The method uses symbolic differentiation to create exact solution-forcing pairs. 
The data generation file is `$LEADS_DATA/Michael Penwarden/allen_cahn/gen_data_wds.py` with data residing there.

## PDE Formulation
The Allen-Cahn equation with parameter $\lambda = 0.1$:
$$\lambda(\partial^2 u/\partial x^2 + \partial^2 u/\partial y^2) + u(u^2 - 1) = f$$
Domain: $[-\pi, \pi]^2$ discretized on N×M grid (default 128×128) with homogeneous Dirichlet boundary conditions.

## Manufactured Solution
The solution $u(x,y)$ is constructed as a sum of three terms with randomized coefficients:
$$u =\frac{(\pi^2 - x^2)(\pi^2 - y^2)}{\pi^4} \sin(c₁πx)\sin(c₂πy) + \cos(c₂πx²)\cos(c₃πy²) + \sin(c₃x³)\cos(c₄y³)$$
where $c_i \sim U(0,1)$ are sampled independently for each training example.

The forcing term f is computed symbolically via SymPy then evaluated numerically.

## Dataset Structure
- **Format**: WebDataset sharded tar archives
- **Size**: 100k samples 
- **Shard size**: 1000 samples per tar file
- **Per sample**:
  - `u.npy`: solution field (N×M float32)
  - `f.npy`: forcing field (N×M float32)
  - `meta.json`: coefficients {c₁, c₂, c₃, c₄} and grid dimensions

Note that there are 5 images, corresponding to the first five samples so one can easily examine the equation. 

## Training/Validation/OOD (testing) splits
The validation set is exactly the same as the training distribution.

To test the OOD generalization, we use completely different right-hand sides. 
### Polynomial OOD (`PDEManufacturedPolyOOD`)

The solution is constructed from an asymmetric mixed cubic polynomial passed through a tanh saturation:

$$u = \frac{(\pi^2 - x^2)(\pi^2 - y^2)}{\pi^4} 0.8\tanh\!\left(0.5\left(c_1 x^2 y + c_2 x y^2 + c_3 x^3 + c_4 y^3 + 0.2xy\right)\right)$$

where $c_i \sim U(-0.05, 0.05)$. The small coefficient range keeps the argument of tanh moderate so the solution stays away from saturation, producing smooth fields with mild asymmetric structure. 
The tanh nonlinearity is mainly for boundedness.

### Radial OOD (`PDEManufacturedRadialOOD`)

The solution is a superposition of a radial tanh interface and a Gaussian bump:

$$u = \frac{(\pi^2 - x^2)(\pi^2 - y^2)}{\pi^4} c_1 \tanh\!\left(0.3(r^2 - c_2)\right) + c_3 \exp\!\left(-0.5\, c_4\, r^2\right), \quad r^2 = x^2 + y^2$$

with $c_1 \sim U(-0.8, 0.8)$, $c_2 \sim U(0.5, 4.0)$, $c_3 \sim U(-0.3, 0.3)$, $c_4 \sim U(0.5, 2.0)$. The parameter $c_2$ controls the radial position of the diffuse interface, while $c_4$ sets the width of the Gaussian. 

The files are stored as 
```
$LEADS_DATA/Michael Penwarden/allen_cahn/allen_cahn_wds
  ood_poly
  ood_radial
  train
  val
```

There are 100000 examples in train, 20000 examples in val and 10000 examples in ood for each type. 

## Burgers’ Equation Dataset

We also generated training data by numerically solving the 1D viscous Burgers’ equation with random initial conditions drawn from a controlled spectral prior.  Unlike the Allen–Cahn dataset (which uses a manufactured solution approach), this dataset is generated via explicit numerical time integration of the PDE. Randomness enters through both the initial condition and the viscosity parameter.

The data are written as WebDataset shards via a Python generator script as in the AC dataset. 

## PDE Formulation

We consider the one-dimensional viscous Burgers’ equation:
$$
\partial_t u + u \, \partial_x u = \nu \, \partial_{xx} u,
$$
interpretted on space-time domain $[0, 1]^2$.

In conservative form (as implemented numerically):
$$
\partial_t u = \nu \, \partial_{xx} u - \tfrac{1}{2} \partial_x(u^2).
$$


## Numerical Discretization

### Spatial Discretization
- Uniform grid with `nx` points (e.g. 512 during generation)
- Second-order central finite differences for both terms.

### Time Integration
- Explicit forward Euler scheme
- Time step chosen according to:
$$
\Delta t = \frac{0.5}{\nu \, n_x^2}.
$$

## Random Conditions Construction
Fourier coefficients are sampled as:
$$
\alpha_k, \beta_k \sim \mathcal N\!\left(0, \sigma^2 (k^2 + \tau^2)^{-\gamma/2}\right),
$$
with fixed parameters:
- $\gamma = 2$
- $\tau = 5$
- $\sigma = 25$

The real-valued initial condition is formed as:
$$
u_0(x) = \sum_k c_k e^{2\pi i k x},
$$
where $c_k \sim a_k - ib_k$ with apprioriate adjustment for purely real initial conditions. 

The viscosity parameter $\nu$ is sampled log-uniformly:
$$m
\nu = 2 \times 10^{-e}, \qquad e \sim \mathcal U(2, 4).
$$

ChatGPT claims: This spans regimes from moderately diffusive flows to near-shock-forming dynamics, encouraging models to generalize across stiffness scales.

## Interpolation and Downsampling

The PDE is solved on a space–time grid.  
The resulting solution $u(x,t)$ is then:
- Interpolated using bicubic splines (`RectBivariateSpline`)
- Resampled onto a fixed grid:
  - Spatial resolution: $N$ (default 128)
  - Temporal resolution: $T$ (default 128)


## Dataset Structure
- **Format**: WebDataset sharded tar archives
- **Size**: 100k samples (80/20 split as above)
- **Shard size**: 1000 samples per tar file 
- **Per sample**:
    - `u.npy`: solution field of shape `(T, N)` (float32)
    - `meta.json`: dictionary containing the $\nu, N, T$. 

# Data Module 
With the data generated, we can easily write a `LightningDataModule` which navigates and load the WebDataset pieces and collates them into batches. 
We encourage the reader to first glance at [the Lightning documentation](https://lightning.ai/docs/pytorch/stable/data/datamodule.html) for details regarding this module.
For our usage, the code is in `datasets/allen_cahn_data.py` with no explicitly interesting structure compared to the idiomatic `Datamodule` and so we shall skip further discussion. 

## Combined Data Module

As part of the experiment, we test whether pretraining on Burgers' equation on top of Allen-Cahn data; this is motivated by the fact that pretraining on the advection/diffuion performs better than just a single one. 
The combined data loader is currently very simple, consisting of a `AggregateDataModule
```
class AggregateDataModule(LightningDataModule):
    def __init__(self, dms: List[LightningDataModule], sampling_probs=[0.5, 0.5], epoch_length: int=1000,
                 val_length: int=1000):
        super().__init__()
        self.datamodules = dms
        assert len(dms) == len(sampling_probs), "Probability should be equal to the number"
        self.sampling_probs = sampling_probs
        self.epoch_length = epoch_length
        self.val_length = val_length

```
which essentially stores data modules, and samples the data modules according to the user.
As written, due to the way WDS shards work, it's not given, unless through iteration, how big a dataset is.
Thus, the data loader serves up the next batch according to randomness and simply keeps on looping the data module if it's exhausted. 
```
    def __next__(self):
        if self._steps >= self._length:
            raise StopIteration
        
        # Sample which dataset to use
        dataset_id = np.random.choice(self.num_loaders, p=self.sampling_probs)
        try:
            batch = next(self.iterators[dataset_id])
        except StopIteration:
            # Restart this iterator and try again
            self.iterators[dataset_id] = iter(self.dataloaders[dataset_id])
            batch = next(self.iterators[dataset_id])
```

-------------------------

# Pretraining with MAE
Now that the data portion is understood, we turn to the training aspect.

We first discuss how the yaml file works and discuss MAE as it naturally arises.
The basic structure correspond to a standard LightningCLI file structure with required `trainer, model, data` and auxillary (such as `optimizer` and `lr_scheduler`) options to plug in.
For a basic introduction, please read the tutorials [here](https://lightning.ai/docs/pytorch/stable/cli/lightning_cli.html#lightning-cli) before proceeding.

As our exemplar, consider the `allen_cahn.yaml`, which is the main yaml that we use to pretrain. 
Note that the `trainer` and `data` are quite standard: for the `data`, we pass in obvious arguments related to the data loader: the batch sizes and the total number shards (e.g. the dataset size).
As for `trainer`, we only include loggers and plotting/timing callbacks which we skip for now; these are not needed for the model to run, but are nice to have such as having plots in MLFlow midtraining.
Thus, we turn to `model`.

## Structure of Task
Under `model`, the first `class_path` should be of a subclass of `Task` (in our case `MAETask`).
A `Task` (defined in `__init__.py`) is composed of a backbone (usually a transformer), taskhead(s), tokenizer, and preprocessor and has the following initialization:
```
  class Task(LightningModule):
    def __init__(
        self,
        backbone: Backbone,
        taskhead: TaskHead | Sequence[TaskHead],
        tokenizer: Tokenizer | None = None,
        preprocess: TaskPreprocess | None = None,
        *,
        preprocess_first: bool = False,
        **kwargs,
    ):
```
For the most mundane `Task`, one only needs a backbone and taskhead, the remaining components will be initialized as identity and will not effect training/inference. 

A `Task` has a `forward` function built in, and in general should be flexible enough. It processes data as follows
```
x = data -> x = tokenize(x) -> x = preprocess(x) -> x = backbone(x) -> return head(s)(x)
```
There is an argument `preprocess_first` which flips the preprocess and tokenizer step
```
x = data ->  x = preprocess(x) -> x = tokenize(x) -> x = backbone(x) -> return head(s)(x)
```

As such, the *only thing* we need to do in the `MAETask` is to define what a training step and validation step looks like:
```
  def training_step(self, batch: dict, batch_idx: int):
    # Change if DataLoader are in different formats
    forcing, sol = batch["forcing"], batch["solution"]

    # This calls one of the above workflows depending on preprocess_first
    outputs = self.forward(forcing)

    total_loss = 0

    # This accomodates multiple taskheads at once
    for output, head, target in zip(outputs, self.taskhead, sol):
        total_loss += head.loss(output, sol)  

    return total_loss
```
With the above snippet, let us now transition to task head which was mentioned in the above snippet explicitly.
We're working backward through the MAE pipeline. 

## Taskhead
In general, *the taskhead generally maps the output of the backbone to something which can be a single loss scalar.* 
The simplest taskhead can simply include a reshapes and linear layers mapping the sequential outputs back into physical space. 

When using multiple taskheads, it is best to implement a `loss` function associated with the task. 
This allows one to assign different losses for different taskhead. 

Turning specifically to MAE `MAEHead` in `tasks/mae_model.py`, MAE itself works by:
1. Splitting an image into patches
2. Masking out a large fraction
3. Encoding only the visible patches with a encoder
4. Decoding to reconstruct the masked patches with a decoder
5. Computing reconstruction loss only on the masked regions 

This head implements **steps 4-5** and let's proceed step-by-step. 
In the initialization, 
```
class MAEHead(TaskHead):
    def __init__(
        self,
        tile_size: int,
        patch_size: int = 8,
        embed_dim: int = 512,
        in_chans: int = 768,
        decoder_depth: int = 1,
        decoder_dim: int = 512,
        loss_type="l2",
    ):
```
the `tile_size` is the dimensions of the images/data with `patch_size` the size of the patches. 
This means we can set `self.sequence_length` as the total number of patches `(tile_size / patch_size) ** 2`. 
The remaining parameters feed into `MAEDecoderTIMM`, which is a decoder typically used in MAE from the `lightly` library. 
In general, a very shallow decoder is needed for MAE as we want the bulk of the processing to be to generate an excellent latent space.

### MAE forward
This is somewhat technical piece of code, however there are some general points to notice. 
First, note that the forward is of definition 
```
def forward(
        self, latent: torch.Tensor, **kwargs
    )
```
which is what **all** the components should be. 
Various arguments should be passed via dictionaries through the Python `kwargs` system.
With this, the forward function computes and returns a tuple consisting of 
1. `x_pred`: This is computed by passing the latent space into the decoder, masking out the patches which are supposed to be masked, and then using the decoder to map it to pixel space. 
Full details are left out, as it's not important. 
2. `target`: The original patches; one can simply just obtain them from the input data. 

With the two, it is then easy to calculate the loss, which is an obvious computation that we skip. 

### Corresponding yaml 
In our `allen-cahn.yaml`, we see that the corresponding part is 
```
    taskhead:
      - class_path: leads_foundry.tasks.mae_model.MAEHead
        init_args:
          tile_size: 128
          embed_dim: 768 # Should match embed_dim from backbone
          in_chans: 1
          decoder_depth: 1
          decoder_dim: 512 # Something small again
          loss_type: "l2"
```
Note that the dash before `class_path` indicates a list is being passed in and any arguments one wants to pass in. 
Also, there are compatibility constraints here which PyLightning does not handle well. 
In particular, note that 768 (the embedding dimensions) should equal the backbone; *there is minimal error checking in the yaml* and so you must take care while setting these parameters. 

## Backbone 
The backbone is the heart of the foundation model, and typically is some transformer but can be any sort of sequence-to-sequence map. 
This would be "step 3" from above. 
In our case, we use a `ViTBackbone` (Vision Transformer) which resides in `backbone/vit.py`.
This is a standard ViT: patches are embedded via a convolutional projection, positional encodings are added, and then a stack of standard multi-head self-attention blocks processes the sequence.
Register tokens (following [Darcet et al. 2023](https://arxiv.org/abs/2309.16588)) are prepended to the patch sequence to absorb global artefacts; they are stripped before the output is returned. 

```
    backbone:
      class_path: leads_foundry.backbones.vit.ViTBackbone
      init_args:
        in_chans: 1
        img_size: 128
        patch_size: 8
        embed_dim: 768
        depth: 12
        num_heads: 12
        num_register_tokens: 8
```

## Preprocess/Tokenizing 

In our framework, the `preprocessor` is typically the part of the pipeline where randomness is introduced. 
In the case of MAE, this preprocessing stage handles both normalization and the stochastic masking strategy that defines the self-supervised learning task.
This would be steps 1 and 2 from above where we patchify and mask out parts. 
There are two components in the `forward` which deserves attention:

1. `iqr_with_rolloff`: one can think of this as a normalization step as it subtract the median and scale by the IQR. 
The ``rolloff`` corresponds to removing extrema ±10 IQR by compressing them logarithmically: rolloff_iqr + log₂(|x|/rolloff_iqr). 
2. `priority_masking`: by using `lightly`, this process takes patches and sorts the patches via standard deviation. The patches to mask are then selected from the ``high`` std-dev case. 

The above can be modified for different types of problems or pretraining, and are really intended as one of many ways to preprocess the data. 
Thus the actual content of the `forward` function is skipped, but we again emphasize that the definition is fo 
```
    def forward(
        self, images: torch.Tensor, **kwargs
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
```
where we use `kwargs` and output a dictionary for the other stages of the pipeline.

As for the yaml file, the snippet is the only preprocessing part: 
```
    preprocess_first: true
    preprocess:
      class_path: leads_foundry.tasks.mae_model.MAEPreprocess
      init_args:
        patch_size: 8
        mask_ratio: 0.75
```

Finally, in this particular case, we actually kept the tokenizer *within* the backbone as discussed above. 
This is purely a simplification as typically ViT-like architecture learn the latents from their pretrained tokenizer. 

## Putting it all together
Thus, the full model part of the yaml looks like 
```
model:
  class_path: leads_foundry.tasks.mae_model.MAETask 
  init_args:
    preprocess_first: true
    preprocess:
      class_path: leads_foundry.tasks.mae_model.MAEPreprocess
      init_args:
        patch_size: 8
        mask_ratio: 0.75
    backbone:
      class_path: leads_foundry.backbones.vit.ViTBackbone
      init_args:
        in_chans: 1
        img_size: 128
        patch_size: 8
        embed_dim: 768
        depth: 12
        num_heads: 12
        num_register_tokens: 8
    taskhead:
      - class_path: leads_foundry.tasks.mae_model.MAEHead
        init_args:
          tile_size: 128
          embed_dim: 768 
          in_chans: 1
          decoder_depth: 1
          decoder_dim: 512 
          loss_type: "l2"
```
------

# How to run
One can run one yaml as such 
```
python -m leads_foundry.train_network test -c allen_cahn.yaml
```
Notice that `train_network.py` is extremely sparse, and all logic is provided via the yaml and `Task` system.
However, in our particular sweep, it's also easy to control this via bash/Python scripts. 
We actually recommend running with `run_sweep_pretrain.py` which will perform the experiment of 
1. Training three backbones with the only different parameter being the size of pretraining set (1e3, 1e4, 1e5 samples).
2. For finetuning (discussed below) dataset size of (1e3, 1e4, 1e5 samples), load the backbone and see if the backbone pretraining size makes a difference. 
3. Finally, finetune without a backbone. 
This does take awhile to run, and we will discuss the results at the bottom. 

While training, one can monitor this by either examining the csv logs located `exp1/logs/allen_cahn/` and navigating to the appropriate `metrics.csv` or use MLFlow. 
To do this, run
```
mlflow server --backend-store-uri sqlite:///mlflow.db --port 5001
```
in the `exp1` directory (or change the `mlflow.db` to the appropriate database). 
Then, simplify navigate to `localhost:5001`; if one is on a cluster, this is appropriate to run on the login node abd tunnel to it `ssh -N -L localhost:5001:localhost:5001 CLUSTER`.



----------
# Finetuning phase

Finetuning and pretraining is very similar; however, we want pretraining to generally be self-supervised with vast amounts of data while finetuning will naturally be data limited. 
Pragmatically, the only differences between the two, when one goes from pretraining a model to actually using it, is 
1. Switch of dataset
2. Switch of taskhead. 

In our example case, we still use the Allen-Cahn data, meaning that we don't have to change that. 
However, the task head is changed to a single head: 
```
    taskhead:
      class_path: leads_foundry.tasks.segmentation.SegmentationHead
      init_args:
        num_features: 768 
        loss_type: "l1"
        upsample_factor: 8 
```



-----------


# Results 

To reiterate, we do the following: 
1. Pretrain on 1e3-5 Allen-Cahn data using MAE on only the forcing function.
2. Finetune using the same dataset on the actual differential operator with the 3 different pretrained backbones. 
3. We also finetune without any pretraining on the same data. 
4. See how the finetuned models perform on OOD datasets.
5. Repeat the above using 2e3-5 Allen-Cahn + Burger's data (e.g. half Allen-Cahn, half Burger's). 

The objective is to see what the effect on finetuning is. 

Note: regarding the plots, they're generated from MLFlow, and so the number 1, 10, 100 indicates 1e3, 1e4, 1e5 respectively.

## Loss 
### Pretraining
Looking at the MAE pretraining, we see that overfitting happened for 1e3 data while we can probably train 1e5 dataset more. 
However, we are sticking with the budget and hyperparameters constant for all the pretraining.

![alt text](images/pretrain_loss.png "Pretrain loss")

### Finetuning with pretrained backbone 
There are 9 different plots here, but that is messy, so let us tell a story here. 
First, we consider a *fixed pretrain backbone* and altering the amount of data. 
In the plot below, we see that 1e3 is not enough data, however we reach a saturation point at 1e4/1e5 finetuning example. 
For sake of clarity, I leave out the other two plots trained with different backbones, but the same behavior is reflected there

![alt](images/finetune_data.png "Finetune data ablation")

However, the interesting case is when we change the backbone size. 
Ignoring the finetuning on only 1e3 case (as it might be already overfitting a bit), increasing the backbone training size helps a bit: 

![alt](images/backbone_increas.png "BB data ablation")

For completeness, here is the final **train** values; overall, there's help for trainin gloss, but this is not really reflected clearly in validation.

![alt](images/train_loss.png)


## Why pretrain? 

The real results comes when we compare the above against a model which does zero finetuning. 
We compare using a randomly initialized backbone finetuned on 1e5 data points, and compare it against one where we only finetune on 1e3 data, a disparity of two orders of magnitude! 
Below, we see that all other factors equal, the use of a pretrained backbone allows one to effectively "scale" up the number of data! 

![alt](images/comparison_pretrain.png) 


We believe this is one of the real gains from using a pretrain. 
Furthermore, the OOD is also useful.
On the radial dataset, the test loss using no pretraining is 0.3 on all, while averaging roughly 0.26 loss on the backbone ones however to be frank, the actual visualized solution below suggest that the method is not really generalizing well. 

![alt](images/plot_ood_poly.png)

## Why pretrain with different data? 
We also considered the case where we used the `AggregateDataModule`, which we use to combine Allen-Cahn and Burger's time-space data together. 
In theory, knowing quantities about Burger's is quite useless, however, we do see some marginal advantages as seen below. 
Here we see the plot of finetuning on two models: one trained on a backbone of just 1e5 AC data, while the other is finetuned on both AC and Burger's (albeit doubled the number of steps). 

<!-- Burger's ablate data / only burger's -->

![alt](images/ac_burger_val.png)

We see that using the backbone with Burger's offer somewhat faster convergence per step, though both end at the same validation loss. 

This is actually *more* impactful for the smaller finetuning dataset as seen below.
Now, we compare the finetuning with less data but the same set up as above. 

![alt](images/ac_burger_val_2.png)

In other words, **more** data during pretraining gives a much better inductive bias, even if the dynamics are drastically different. 
However for the OOD, there really isn't too conclusive of evidence. 

