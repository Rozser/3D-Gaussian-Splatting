from diff_gaussian_rasterization import GaussianRasterizer as _GaussianRasterizer


class GaussianRasterizer(_GaussianRasterizer):
    def forward(self, *args, **kwargs):
        outputs = super().forward(*args, **kwargs)
        if isinstance(outputs, tuple) and len(outputs) == 2:
            color, radii = outputs
            return color, radii, None
        return outputs
