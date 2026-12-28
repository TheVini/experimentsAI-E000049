import math
import torch
import torch.nn as nn

EPS = 4e-3          # keeps points strictly inside the ball in float32


def mobius_add(u, v, c):
    uv = (u * v).sum(-1, keepdim=True)
    u2 = (u * u).sum(-1, keepdim=True)
    v2 = (v * v).sum(-1, keepdim=True)
    num = (1 + 2 * c * uv + c * v2) * u + (1 - c * u2) * v
    return num / (1 + 2 * c * uv + c * c * u2 * v2).clamp_min(1e-6)


def expmap0(v, c):
    n = v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.tanh(math.sqrt(c) * n) * v / (math.sqrt(c) * n)


def project(x, c):
    maxn = (1 - EPS) / math.sqrt(c)
    n = x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.where(n > maxn, x / n * maxn, x)


def expmap_at(p, v, c):
    """Exponential map at p in the Poincare ball: p (+) tanh(sqrt(c) lambda_p |v| / 2) v / (sqrt(c) |v|)."""
    lam = 2.0 / (1 - c * (p * p).sum(-1, keepdim=True)).clamp_min(1e-6)
    n = v.norm(dim=-1, keepdim=True).clamp_min(1e-7)
    return mobius_add(p, torch.tanh(math.sqrt(c) * lam * n / 2) * v / (math.sqrt(c) * n), c)


class PoincareMLR(nn.Module):
    """Multinomial logistic regression in the Poincare ball (Ganea et al. 2018, eq. 25), curvature c.

    Class k has a point p_k and a tangent normal a_k. Parameters per class: 2 * dim.
    riem=False: p_k = expmap0(z_k) with z_k a tangent (Euclidean) parameter. riem=True: p_k is itself a ball parameter,
    updated by Riemannian Adam (see optim.py).
    logit_k(x) = lambda_{p_k} |a_k| / sqrt(c) * asinh( 2 sqrt(c) <-p_k (+) x, a_k> / ((1 - c |-p_k (+) x|^2) |a_k|) )
    """

    def __init__(self, dim, n_classes, c, init_mult=1.0, riem=False):
        super().__init__()
        self.c, self.riem = c, riem
        z = torch.randn(n_classes, dim) * 0.05
        if riem:
            self.p = nn.Parameter(project(expmap0(z, c), c))
        else:
            self.z = nn.Parameter(z)
        self.a = nn.Parameter(torch.randn(n_classes, dim) * (init_mult / math.sqrt(dim)))

    def points(self):
        c = self.c
        return self.p.float() if self.riem else project(expmap0(self.z.float(), c), c)

    def forward(self, x):                                   # x: (B, dim) points in the ball
        c = self.c
        p = self.points()                                   # (K, dim)
        a = self.a.float()
        lam = 2.0 / (1 - c * (p * p).sum(-1)).clamp_min(1e-6)      # (K,)
        an = a.norm(dim=-1).clamp_min(1e-6)                 # (K,)
        xm = mobius_add((-p).unsqueeze(0), x.float().unsqueeze(1), c)   # (B, K, dim)
        xm_sq = (xm * xm).sum(-1)
        dot = (xm * a.unsqueeze(0)).sum(-1)
        arg = 2 * math.sqrt(c) * dot / ((1 - c * xm_sq).clamp_min(1e-6) * an)
        return lam * an / math.sqrt(c) * torch.asinh(arg)


ARMS = {  # (geometry, riemannian optimizer for class points, Muon on the head matrices)
    "euclid": ("euclid", False, False),
    "hyp": ("hyp", False, False),
    "euclid_muon": ("euclid", False, True),
    "hyp_muon": ("hyp", False, True),
}


class BasicBlock(nn.Module):
    """ResNet basic block: two 3x3 convolutions with BatchNorm and an identity (or 1x1 projection) shortcut."""

    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(cout)
        self.sc = None if (stride == 1 and cin == cout) else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = torch.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return torch.relu(y + (x if self.sc is None else self.sc(x)))


class Net(nn.Module):
    """Shared conv trunk -> Linear embedding (+BatchNorm) -> norm clip R -> classifier whose geometry is under test."""

    def __init__(self, arm, hp, dim=64):
        super().__init__()
        self.geom, riem, _ = ARMS[arm]
        self.clip_r = hp["clip_r"]
        self.tau = hp.get("tau", 1.0)
        self.c = hp.get("curvature", 1.0)
        self.trunk = nn.Sequential(          # small ResNet (E000049): stem + 4 basic blocks, 128 output features, about 0.6M parameters
            nn.Conv2d(3, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            BasicBlock(32, 32, 1), BasicBlock(32, 64, 2), BasicBlock(64, 128, 2), BasicBlock(128, 128, 2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.emb = nn.Linear(128, dim)
        self.bn = nn.BatchNorm1d(dim)
        nn.init.normal_(self.emb.weight, std=1.0 / math.sqrt(128)); nn.init.zeros_(self.emb.bias)
        if self.geom == "euclid":
            self.cls = nn.Linear(dim, 100)
            nn.init.normal_(self.cls.weight, std=hp["head_init_mult"] / math.sqrt(dim)); nn.init.zeros_(self.cls.bias)
        else:
            self.cls = PoincareMLR(dim, 100, self.c, hp["head_init_mult"], riem)

    def matrix_params(self):
        """The 2-D head matrices that Muon updates in the *_muon arms: the embedding Linear(128, 64) weight and the classifier
        matrices (Euclidean weight; hyperbolic tangent matrix z and normal matrix a). Everything else (convolutions, BatchNorm, biases) stays on AdamW."""
        if self.geom == "euclid":
            return [self.emb.weight, self.cls.weight]
        return [self.emb.weight, self.cls.z, self.cls.a]

    def forward(self, x):
        e = self.bn(self.emb(self.trunk(x)))
        with torch.autocast("cuda", enabled=False):
            e = e.float()
            n = e.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            e = e * torch.clamp(self.clip_r / n, max=1.0)
            if self.geom == "euclid":
                return self.tau * self.cls(e)
            return self.cls(project(expmap0(e, self.c), self.c))
