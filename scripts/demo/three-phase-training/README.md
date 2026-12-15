# Three phase training

The generation of data  (PDE solutions) can be a heavy bottleneck, making the standard supervised training potentially very expensive due to the amount of data needed to be generated.
Furthermore, in actual applications, we might not actually have the real solutions. 

Here, we consider a three-phase solution around this
1. Pretrain on forcing data only to teach the model interpolation and function spaces. 
2. Finetune on easy to generate analytical solutions/forcing pairs. 
3. Use the weights to transfer to a non-supervised, PDE-loss for OOD generalization. 

There is a similar paper [here](https://arxiv.org/abs/2603.15431) which only performs two phase training. 

**Question**: how difficult was it for that paper to train? See below...

# 1D Experiments 
We first examine the feasibilty of this problem using a 1D approach which was useful. 
Consider $u'' = f$, $u'' + u(1-u) = f$ and $u'' + u^3 = f$ with Dirichlet boundary conditions. 
The middle equation is not guaranteed to have a unique solution.


We simplify to only use a two-phase training on a very simple MLP for ease of training; for this section, the phases are: 
1. Train on a sin/cos dataset in supervised fashion.  
2. Transfer to a different dataset tanh(polynmial) using physics-only training.

## Poisson

From the Poisson, we learn that it actually takes a really long time to perform this transfer learning. 
Here is the first phase loss

![alt text](images/poisson-p1-loss.png)

and take the phase 1 weights applied to some OOD functions. Note that the OOD is poor due to scaling and type of functions. 

![alt text](images/poisson-p1-tanh-preds.png)

Now, looking at the second phase loss, notice that it stagnates for a really long time before finding a relevant local minima. 

![alt text](images/poisson-p2-loss.png)

If we glance into the phase 2 training (say around 1400 epochs), that long stretch actually corresponds to predicting more "zero" solution that I reported before. 
In the figure below, note that the orange lines are a lot closer around 0. 

![alt text](images/poisson-p2-preds-epoch.png)

However, in the end, we do get converged results. 

![alt text](images/poisson-p2-preds.png)

## Fisher (should be bad)

If we try this similar training on the $u'' + u(1-u) = f$, we see a similar profile in the loss but the actual predictions are terrible. I'm skipping the phase 1 training figures as they are very good anyways. 
While the loss for phase 2 looks similar to before (plateau before drop), the actual functions are not right.

![alt text](images/fisher-p2-loss.png)
![alt text](images/fisher-p2-preds.png)

Essentially, what's happening is that the model is converging to an entirely different branch. 

## Monotone operator

However, if we look at the well-defined one, it's much better. 
The loss is similar; a plateau where solutions are around 0ish, but then decreases

![alt text](images/cubic-p2-loss.png)
![alt text](images/cubic-p2-preds.png)

Also, note the long plateau at the beginning too. 
Looking at the specific predictions while doing early phase 2 training (epoch 400), we see that it also gets stuck around zero for awhile

![alt text](images/cubic-p2-preds-epoch.png)

Finally, here's a plot to show that the end of phase 1 results. TODO: Marshall needs to explain this a bit more

![alt text](images/interpolation.png)

# FM repo training 
We attempt to replicate the above on the following 
$$
-\Delta u + u^3 = f
$$
with Dirichlet boundary condition which has uniqueness and existence by [mathoverflow](https://math.stackexchange.com/questions/2118371/existence-and-uniqueness-of-delta-u-u3-f). 

I found that similar mechanisms occured from the 1D case. 
My first whack was using a very simple loss 
$$
loss =  ||-FDM(NN(f)) + u^3 - f||^2 + \lambda BC^2
$$
which got stuck in the zeros. 
However, another issue popped up, in that the initial losses was just incredibly high after transfer the model over. 
I suspect what was happening was that CNNs has no implicit bias for smoothness, and our using a finite difference on the decoder, when it's training is causing ``jittering'' between pixels which blows up the loss (see the 1D cases above). 



One way to remedy this is I did a energy minimization instead (e.g. DeepRitz)
In other words, the loss is now 
$$
loss = energy(NN(f)) + \lambda BC^2 
$$
where 
$$
energy(u) = \int \frac{1}{2} (|\nabla u|^2 + \frac{1}{4}u^4 - fu) \, dx
$$
Note that the loss can be negative in this case, but there's two possible advantages. 
1. There's only gradients needed rather than second derivatives, gaining us an order of magnitude for stability
I do suspect that it's partially the use of CNN's as the output (which has really no regularity), and so taking FDM Laplacian operator just blows up at times. 
2. Possibly due to the above, the zero function is not as attractive.


Here is the loss, which is a steady decay. 
![alt text](images/loss-phase3.png)
And here is a sample output, showing that it's not converging to a zero 
![alt text](images/ood-preds.png)
It looks decent, and much better than a zero pred.

Note that we do see that at the middle of training, it does seem to like the zero solution, for example at the 4k epochs: 

![alt text](images/ood-preds-early.png)

## Comparisons
So why do the three phase training? If we take the weights after phase 2 finetuning, and just applied to the OOD, we get somewhat decent results, but not good enough; note that the error bar is an order of magnitude more than the three phase result looks much better.

![alt text](images/no-phase3.png)

But this also asks the question, why do the first two phases? 
I also ran the energy-based minimization from 1. the pretrained weights and 2. just randomly initialized weights. 
Without me copy-pasting the plots, the losses never go negative, which it should, and the initial loss is VERY large. 

Thus, the three phase training does seem to offer some sort of nice benefits. 

One note is that I didn't do any sort of ablation, so in theory, we can get better performance if 



## Appendix 1: 1D energy 
I also looked at the energy after this; it does seem faster/more stable. 
Looking just at the energy-based losses, it converged much faster after transferring... to the point that the loss looks bugged out but the actual predictions are correct. 

![alt text](images/cubic-energy-loss.png)

with predictions

![alt text](images/cubic_p2_preds-energy.png)

Note that we definitely need harder enforcement of the Dirichlet boundary condition, but I think this is a good pointer on the direction. 

## Dual-norm residual head ("Head A")

An alternative phase-3 loss to the energy: measure the residual $-\Delta u + u^3 - f$
in the discrete $H^{-s}$ dual norm. The residual is transformed with the DST-I basis
(which exactly diagonalizes the 5-point Dirichlet Laplacian, so no FD stencil touches
the network output) and each mode is down-weighted by $1/(\lambda + 1)^s$, cancelling
the Laplacian's amplification of decoder jitter. Unlike the energy this needs no
variational structure, so the same head applies to non-self-adjoint PDEs
(e.g. convection-diffusion). Grid-output analogue of the Deep Fourier Residual method
([arXiv:2210.14129](https://arxiv.org/abs/2210.14129)).

- Head: `leads_foundry.tasks.allen_cahn_head.DualNormAllenCahnHead` (knobs: `dual_s`,
  `dual_mass`; `dual_s=1` is $H^{-1}$, `dual_s=2` flattens the jitter response)
- Config: `allen_cahn_dualnorm.yaml` (identical recipe to `allen_cahn_physics.yaml`,
  only the loss differs)
- Driver: `run_dualnorm.py` — reuses the existing phase-1/2 checkpoints; arms
  `ft_dualnorm` / `ft_dualnorm_nofinetune_*` / `ft_dualnorm_nopretrain_*` mirror the
  `ft_physics*` energy runs for direct comparison
- Val metrics: `val_dual_loss_pred` vs `val_dual_loss_true` (the latter is the
  discretization baseline on the grid)

## Appendix: coding changes 
The main change here is the use of the change of heads; we use `allen_cahn_head.py` which simply replaces the old head. 

The loss is simply something like 
```
    def loss(
        self, output: torch.Tensor, target: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        """
        Compute loss.

        In physics mode:  loss = E(output) + boundary_weight * bc_loss
                          where E(u) = mean[½|∇u|² + u⁴/4 − f·u] is the
                          variational energy functional. 
        In standard mode: delegates to CNNSegmentationHead.loss (L1 or MSE).
        """
        forcing = kwargs["forcing"]

        # Boundary loss: u should be 0 on all edges (Dirichlet BC)
        top = output[:, :, 0, :]
        bottom = output[:, :, -1, :]
        left = output[:, :, :, 0]
        right = output[:, :, :, -1]
        bc_loss = (
            top.pow(2).mean()
            + bottom.pow(2).mean()
            + left.pow(2).mean()
            + right.pow(2).mean()
        )

        physics_loss = self._energy(output, forcing) + self.boundary_weights * bc_loss

        assert self.physics_weight <= 1.0, "Weight should not be greater than 1"
        assert self.physics_weight >= 0.0, "Weight should be greater than 0"
        return self.physics_weight * physics_loss + (
            1 - self.physics_weight
        ) * super().loss(output, target, **kwargs)
```