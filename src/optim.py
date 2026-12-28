import torch
from .model import expmap_at, project


class RiemannianAdam:
    """Adam on the Poincare ball for one (K, dim) tensor of points.

    Euclidean gradient g -> Riemannian gradient ((1 - c|p|^2)^2 / 4) g; Adam moments on that gradient
    (ambient coordinates, as in geoopt's RiemannianAdam without transport of the moments); the step is applied with the
    exponential map at p and the result is projected back inside the ball. Learning rate is passed at each step so it
    follows the same schedule as the other parameters.
    """

    def __init__(self, param, c, betas=(0.9, 0.999), eps=1e-8):
        self.p, self.c, self.b1, self.b2, self.eps = param, c, betas[0], betas[1], eps
        self.m = torch.zeros_like(param)
        self.v = torch.zeros_like(param)
        self.t = 0

    @torch.no_grad()
    def step(self, lr):
        if self.p.grad is None:
            return
        self.t += 1
        p, c = self.p.data.float(), self.c
        g = self.p.grad.float() * ((1 - c * (p * p).sum(-1, keepdim=True)) ** 2 / 4)
        self.m.mul_(self.b1).add_(g, alpha=1 - self.b1)
        self.v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v / (1 - self.b2 ** self.t)
        step = -lr * mh / (vh.sqrt() + self.eps)
        self.p.data.copy_(project(expmap_at(p, step, c), c))
        self.p.grad = None
