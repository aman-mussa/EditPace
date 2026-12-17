import torch


class TransformerAdapter:
    def __init__(self, transformer):
        self.layout = None

        def rope_hook(module, args, output):
            if self.layout is None:
                return output
            hidden, image, text = output
            total = self.layout.child.numel()
            image = torch.cat([self.layout.rope(image[:total]), image[total:]])
            if hidden.shape[1] != image.shape[0]:
                raise ValueError("Mixed token/RoPE length mismatch")
            return hidden, image, text

        def modulation_hook(module, args, output):
            timestep, indices = output
            if self.layout is not None and indices is not None:
                total = self.layout.child.numel()
                # Every target token retains noisy conditioning, references retain zero conditioning.
                indices = torch.cat([indices[:, :1].expand(-1, self.layout.count), indices[:, total:]], dim=1)
            return timestep, indices

        self.hooks = [transformer.image_rope_prepare.register_forward_hook(rope_hook),
                      transformer.modulate_index_prepare.register_forward_hook(modulation_hook)]

    def close(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        self.layout = None
