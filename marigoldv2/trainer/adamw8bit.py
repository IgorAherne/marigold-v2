import bitsandbytes as bnb
import torch


class AdamW8bit(bnb.optim.AdamW8bit):
    """bitsandbytes' AdamW8bit with two changes.

    No torch.cuda.synchronize() after every parameter's update (bitsandbytes 0.49 does
    it unconditionally; only paged states need it): the updates are stream-ordered like
    every other kernel, so the results are the same, and the GPU no longer idles between
    ~600 small updates per step.

    A parameter held in half precision is updated on a float32 master of it, and takes
    the master's rounded value. bf16 has eight bits of mantissa: written back into it
    directly, an update under half the weight's last bit is lost whole (at a learning
    rate of 5e-5 every weight of 0.02 or more stands still), and most of a training's
    later steps change nothing. The network computes in half precision as before. The
    masters are what this optimizer optimizes (its ``param_groups``). They take the
    network's weights at the first step, after whatever a start or a resume loaded into
    the network, so a resumed run starts them again from the rounded weights.
    """

    def __init__(self, params, **kwargs):
        groups = [dict(group) for group in params]
        self._rounded = {}  # master -> the network's half-precision parameter
        for group in groups:
            group["params"] = [self._master(p) for p in group["params"]]
        super().__init__(groups, **kwargs)

    def _master(self, p):
        if p.dtype == torch.float32:
            return p
        master = torch.nn.Parameter(p.detach().float())
        self._rounded[master] = p
        return master

    @torch.no_grad()
    def step(self, closure=None):
        if self.is_paged:
            return super().step(closure)
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if not self.initialized:
            self.check_overrides()
            self.to_gpu()
            self.initialized = True
            for master, rounded in self._rounded.items():
                master.copy_(rounded)
        for gindex, group in enumerate(self.param_groups):
            for pindex, p in enumerate(group["params"]):
                rounded = self._rounded.get(p)
                if rounded is not None and rounded.grad is not None:
                    p.grad = rounded.grad.float()
                if p.grad is None:
                    continue
                if len(self.state[p]) == 0:
                    self.init_state(group, p, gindex, pindex)
                self.update_step(group, p, gindex, pindex)
                if rounded is not None:
                    rounded.copy_(p)
                    p.grad = None
        return loss

    def zero_grad(self, set_to_none=True):
        super().zero_grad(set_to_none)
        for rounded in self._rounded.values():
            if set_to_none:
                rounded.grad = None
            elif rounded.grad is not None:
                rounded.grad.zero_()
