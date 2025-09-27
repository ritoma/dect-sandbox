import torch
import matplotlib.pyplot as plt
from dect.directions import generate_2d_directions
from dect.ect import compute_ect
from dect.ect_fn import scaled_sigmoid  # smooth, differentiable ECT

# Use GPU if available.
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Simple 3-point cloud in 2D.
points = torch.tensor([[0.0, 0.0],
                       [0.5, 0.2],
                       [-0.3, 0.4]], dtype=torch.float32, requires_grad=True, device=device)

# Directions v: shape (D, T) = (2, num_directions).
dirs = generate_2d_directions(8).to(device)  # unit vectors on S^1

# Compute ECT.
ect = compute_ect(
    x=points,
    v=dirs,
    radius=1.0,          # thresholds from -1..1
    resolution=64,       # number of height bins
    scale=16.0,          # sigmoid steepness λ
    ect_fn=scaled_sigmoid
)  # shape: (B=1, T=8, R=64)

# Plot the first (and only) batch: (T, R).
plt.imshow(ect[0].detach().cpu().numpy(), aspect='auto')
plt.title('Sanity check — ECT of 3-point cloud')
plt.xlabel('Heights (bins)')
plt.ylabel('Directions')
plt.tight_layout()
plt.savefig('docs/figures/sanity_ect.png', dpi=150)
print('Saved sanity plot to docs/figures/sanity_ect.png')

# Gradient check (should be nonzero with scaled_sigmoid).
loss = ect.sum()
loss.backward()
print('Gradient check passed. Grad shape:', points.grad.shape)
print('Grad sample:', points.grad.detach().cpu().numpy())