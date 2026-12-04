import torch
from captum.attr import (
    IntegratedGradients,
    LayerAttribution,
    LayerGradCam,
    ShapleyValueSampling,
)


@torch.enable_grad()
def grad_cam(model, image, target, layer):
    inputs = image.detach().unsqueeze(0).requires_grad_()
    activations = LayerGradCam(model, layer).attribute(inputs, target=target, relu_attributions=True)
    heatmap = LayerAttribution.interpolate(activations.detach(), image.shape[-2:], interpolate_mode="bilinear")[0, 0]
    return heatmap / heatmap.amax().clamp_min(torch.finfo(heatmap.dtype).tiny)


@torch.enable_grad()
def grad_cam_plus_plus(model, image, target, layer):
    inputs = image.detach().unsqueeze(0).requires_grad_()
    captured = []
    handle = layer.register_forward_hook(lambda _module, _inputs, output: captured.append(output))
    try:
        score = model(inputs)[0, target]
    finally:
        handle.remove()
    activations, = captured
    gradients, = torch.autograd.grad(score, activations)
    activations = activations.detach().float()
    gradients = gradients.detach().float()

    squared = gradients.square()
    activation_sum = activations.sum(dim=(-2, -1), keepdim=True)
    denominator = 2 * squared + activation_sum * squared * gradients + 1e-6
    positive = gradients > 0
    coefficients = squared.masked_fill(~positive, 0) / denominator.masked_fill(~positive, 1)
    weights = (coefficients * gradients.clamp_min(0)).sum(dim=(-2, -1), keepdim=True)
    activation_map = (activations * weights).sum(dim=1, keepdim=True).clamp_min(0)
    heatmap = LayerAttribution.interpolate(activation_map, image.shape[-2:], interpolate_mode="bilinear")[0, 0]
    return heatmap / heatmap.amax().clamp_min(torch.finfo(heatmap.dtype).tiny)


@torch.enable_grad()
def integrated_gradients(model, image, baseline, target, *, steps=64, batch_size=4):
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be positive")

    attribution = IntegratedGradients(model).attribute(
        image.detach().unsqueeze(0),
        baselines=baseline.detach().unsqueeze(0),
        target=target,
        n_steps=steps,
        internal_batch_size=batch_size,
        method="gausslegendre",
    )
    return attribution[0].detach()


@torch.no_grad()
def patch_shap(model, image, baseline, target, *, grid=7, samples=32, batch_size=4, seed=42):
    height, width = image.shape[-2:]
    if not 1 <= grid <= min(height, width) or samples < 1 or batch_size < 1:
        raise ValueError("SHAP grid must fit the image and samples and batch_size must be positive")

    rows = torch.arange(height, device=image.device) * grid // height
    cols = torch.arange(width, device=image.device) * grid // width
    patches = rows[:, None] * grid + cols[None, :]
    patch_sizes = torch.bincount(patches.flatten(), minlength=grid**2)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        attribution = ShapleyValueSampling(model).attribute(
            image.unsqueeze(0),
            baselines=baseline.unsqueeze(0),
            target=target,
            feature_mask=patches[None, None],
            n_samples=samples,
            perturbations_per_eval=batch_size,
        )
    return attribution[0, 0] / patch_sizes[patches]
