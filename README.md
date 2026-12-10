[![Code style: ruff](https://img.shields.io/badge/code%20style%20-%20ruff%20-%20orange)](https://github.com/astral-sh/ruff)
[![Linter: ruff](https://img.shields.io/badge/linter%20-%20ruff%20-%20blue)](https://github.com/astral-sh/ruff)
[![Python Version](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-purple)]()


# LEADS Foundry 

This repo will contain tools for pretraining and fine tuning foundation models.

![LEADS Foundry Architecture Diagram](docs/_static/architecture-diagram.png)

## Dictionary 

| Term | Definition | Example(s) |
|------|------------|-------------|
| **Data Loader** | Component that indexes and loads raw scientific files (`.exo`, `.vtk`, `.pvd`,…). Handles file discovery, lazy loading, and returns unprocessed field arrays or meshes with relevant metadata. | LEADS Atlas |
| **Data Transforms** | Pure functions or small modules applied to scientific data. Handled in the data loader. | Normalization, mesh-to-grid projection |
| **Data Module** | `Lightning` structure that wraps the loader with batching information. Defines train/val/test splits, calls data loaders, and dispatches preprocessing hooks via `yaml`. |  |
| **Preprocessing Module** | `nn.Module` applied performing task-specific **stochastic** preprocessing before tokenization or backbone. Especially used for self-supervised learning to generate labels. Typically removed from pipeline in finetuning or inference.  | MAE masking, adding of noise, BERT's MLM |
| **Tokenizer** | `nn.Module` converting transformed data into a sequence of discrete or continuous tokens that match the backbone’s required input format. In data modules with homogeneous data sets, multiple tokenizers would be needed.| ViT patch embedding, LLM tokenizer |
| **Backbone** | Core `LightningModule` performing sequence-to-sequence. Consumes tokens, outputs latent representations. | Transformer, Mamba |
| **Task Module (Heads)** | `nn.Module`s mapping backbone outputs to quantities of interest/pretraining tasks. Multiple heads may be applied to a single backbone output assuming compatible preprocessing module.  | MAE reconstruction head, operator prediction head |
| **Feature Extractor** | End-to-end pipeline up to the backbone latent output: transforms → preprocessing (optional) → tokenization → backbone. Used for finetuning learning to be transferred. |  |
| **Task** | Fully assembled system from raw data → loader → transforms → model → task head(s). Defines the learning objective and training procedure.  Composed of **tokenizer(s)**, **backbone** and **task module(s)**.| MAE pretraining task, autoregressive pretraining task |

<!-- 
## Mathematical Nomeclature
We adopt the following language to remove all confusion; let
$$\{X_i\}_{i=0}^N, \{Y_i\}_{i=0}^N$$ be the data and labels respectively.
In the case of self-supervised learning, $Y_i$ can itself be a function of $X_i$.
For now, we assume that each $X_i$ contains either 1D, 2D or 3D multi-modal data, but not mixed dimensionality.

In the pretraining process, we are primarily focused on training on massive amounts of data on a selection of $n$  *pretraining tasks*. 
Example of pretraining tasks include 
- next time step prediction with MSE loss
- classification of data as hyperbolic/parabolic with x-entropy 
- the self-supervised MAE task.

Each pretraining task attaches to the end of the transformer or *backbone*. A very standard backbone is perhaps a ViT if we only consider 2D, square domains. Specifically, the backbone maps $\tilde X \rightarrow U \rightarrow V$ where $U, V$ is a high dimensional latent space of sequences of the same dimension and $\tilde X$ the space of preprocessed data (see below), hence pretraining tasks map $V \to  \mathbb{R}$ in order to map to a loss.

Similarly, *finetuning tasks* will also map $V$ to the relevant (potential vector valued) quantities of interest.
Finetuning task may overlap with pretraining tasks and includes 
- outputting the solution given a forcing function-
- shape optimization given input shapes-
- simple time stepping.

The process from data into the backbone is a difficult process.
We assume that the data itself will go through a *preprocessing* phase; this phase includes normalization of both values and coordinates, and handling of symmetries.
This preprocessing phase is almost certainly necessary as NNs like the values to be normalized for training stability; this maps $X_i \to  \tilde X_i$.
Since $\tilde X_i$ can be multimodal, the key now is *tokenizing* various data modalities:
1. Images/plots of functions - standard ViT tokenizer approach of decomposition into patches and using a linear projection onto $U$.
2. Language description of problem - use a pretrained language tokenizer (frozen during foundation model pretraining), and use an embedding matrix onto $U$.
3. Graph data of domain - (MJ don't know how without blowing up the number of tokens which is bad...)
Note that tokenization is intimidately tied to the self-attention mechanism, and in general a "transformer" includes this as the tokenizer/embedding matrices cannot be replaced in general. 

When we refer to the use of "encoding", we refer to the entire framework, mapping input data $X_i \to V$ into the latent space before the pretraining task.
Consequently, "decoding" is simply the pretraining task head, or finetuning heads which maps $V$ into $\mathbb{R}$ or $\mathbb{R}^n$. -->

## Programmatic 

- Task: a LightningModule overarching class which has a forward method, defining the actual tokenization and pass through the backbone and the task heads, and training_step method which details the full process through the loss. 

TODO: insert more conditions as they come up; for now, they're a bit nebulous. 
What about task tokens when considering different tasks? 
Need to put in formal coding conditions. 

- Feature

- Task heads: a nn.Module which takes the output of the backbone and returns a value of interest. We assume for pretraining/finetuning, that each task head has a loss method which returns the loss value corresponding to the output for the task. 

- Tokenizer: a nn.Module which converts the preprocessed data into some latent space; however, for simple tasks, the tokenizer is usually built into the backbone. 

TODO: we discussed last time about the dataloader providing the task information right? 
TODO: oof, in finetuning, to load we need the class to be passed in. 


We define abstract classes for the components of a foundation model,

- `Backbone` is a subclass of `LightningModule` with forward function, $U \rightarrow U$. We use a `LightningModule` instead of a `nn.Module` because the former supplies a `freeze` function. TODO: there's the BackboneFinetuning callback which will take care of this eventually. 
- `Tokenizer` is a subclass of `nn.Module` with forward function, $X \rightarrow U$
- `TaskHead` is a subclass of `nn.Module` with forward function, $U \rightarrow Y$
- `Task` is a subclass of `LightningModule` and defines the training loop. Its constructor must create a `Backbone`, `Tokenizer`, and `TaskHead`. Following the `LightningModule` specification, `training_step` and `configure_optimizers` must be defined.


## Workflow

1. Define a `Task` with a `Backbone`, `Tokenizer`, and `TaskHead`
2. Define a `L.LightningDataModule`
3. Define a `L.Trainer` and train the `Task` with the `LightningDataModule` or use CLI. 

## Example

See [scripts/minimal_example/README.md](scripts/minimal_example/README.md) for a simple example.

## Install

If you haven't already, install uv, a package manager/project environment manager for python,

`curl -LsSf https://astral.sh/uv/install.sh | sh`

If you have a script, `main.py`, run it through uv,

`uv run main.py`


## TODO

- Add workflow for SLURM
- Folder structure cleanup for YAML and model structure
- Incorporate DataLoaders from Eric and Curtis
- Modify code and add style guide for typing. Ideally, we'd have a standard that fully specifies input/output shapes. Enforce standard with jaxtyping? https://docs.kidger.site/jaxtyping/
