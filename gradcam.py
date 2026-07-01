

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output):
        # NOTE: do NOT call .detach() here. generate() below needs to run
        # torch.autograd.grad(outputs=target, inputs=self.activations, ...),
        # which requires self.activations to still be part of the live
        # computation graph. Detaching it here disconnects it from the graph
        # and causes: "RuntimeError: One of the differentiated Tensors does
        # not require grad".
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def remove_hooks(self):
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(self, input_tensor: torch.Tensor, class_idx: int = None):
        # 1. Ensure the model is in eval mode and clear previous gradients
        input_tensor = input_tensor.requires_grad_(True)
        self.model.eval()
        self.model.zero_grad()

        # 2. Forward pass to get output and capture activations
        # We need the activations from the target_layer
        output = self.model(input_tensor)
        probs = F.softmax(output, dim=1)

        if class_idx is None:
            class_idx = int(output.argmax(dim=1).item())

        # 3. Use autograd.grad to get gradients directly for the target_layer output
        # This replaces the need for the backward hook
        target = output[:, class_idx].sum()
        
        # Calculate gradients of the target score w.r.t the activations of the target layer
        gradients = torch.autograd.grad(
            outputs=target,
            inputs=self.activations,
            grad_outputs=torch.ones_like(target),
            retain_graph=True,
            create_graph=True,
            only_inputs=True
        )[0]

        # Now gradients and self.activations are populated
        grad_vals = gradients[0]      # [C, H, W]
        act_vals = self.activations[0] # [C, H, W]

        # Importance weight per channel = average gradient over space.
        weights = grad_vals.mean(dim=(1, 2))  # [C]

        cam = torch.zeros(act_vals.shape[1:], dtype=torch.float32, device=act_vals.device)
        for i, w in enumerate(weights):
            cam += w * act_vals[i]

        cam = F.relu(cam)
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        return cam.detach().cpu().numpy(), probs.detach().cpu().numpy()[0], class_idx


def overlay_heatmap(cam: np.ndarray, original_bgr: np.ndarray, alpha: float = 0.45):
    """
    Resizes the (small) Grad-CAM map up to the original image size, colours
    it with a thermal colormap, and blends it on top of the original image.

    Args:
        cam:           2D array, values in [0, 1]
        original_bgr:  HxWx3 uint8 image in OpenCV's BGR channel order
        alpha:         heatmap opacity in the blended overlay

    Returns:
        overlay_bgr, heatmap_bgr  (both HxWx3 uint8, BGR)
    """
    h, w = original_bgr.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))
    heatmap_uint8 = np.uint8(255 * cam_resized)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    overlay_bgr = cv2.addWeighted(heatmap_bgr, alpha, original_bgr, 1 - alpha, 0)
    return overlay_bgr, heatmap_bgr