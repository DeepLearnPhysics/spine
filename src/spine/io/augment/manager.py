"""Augmentation manager."""

from typing import Any

from spine.config.factory import parse_module_config
from spine.data import Meta, TensorData

from .calibration import CalibrationAugment
from .crop import CropAugment
from .diffusion import DiffusionAugment
from .flip import FlipAugment
from .jitter import JitterAugment
from .mask import MaskAugment
from .response import ResponseAugment
from .rotate import RotateAugment
from .spatial import discover_spatial_products
from .translate import TranslateAugment


class AugmentManager:
    """Generic class to handle ordered data augmentation modules."""

    _modules = {
        "calibration": CalibrationAugment,
        "mask": MaskAugment,
        "response": ResponseAugment,
        "crop": CropAugment,
        "diffusion": DiffusionAugment,
        "jitter": JitterAugment,
        "flip": FlipAugment,
        "rotate": RotateAugment,
        "translate": TranslateAugment,
    }

    def __init__(
        self,
        **augmenters: Any,
    ) -> None:
        """Initialize the augmentation manager.

        Parameters
        ----------
        **augmenters : mapping, optional
            Ordered mapping of augmentation module configurations.
            If the configuration key matches a registered augmentation
            name (e.g. `crop`, `jitter`, `mask`, `rotate`, `translate`), the
            `name` entry can be omitted. If using a custom label to
            instantiate multiple augmenters of the same type, specify
            the module type explicitly through `name`. Alternatively, provide
            a ``stages`` list of named provider entries in execution order.

        Returns
        -------
        None
            This method does not return anything
        """
        if not augmenters:
            raise ValueError("Must provide at least one augmentation module.")

        # Instantiate enabled modules in the user-provided execution order
        try:
            parsed = parse_module_config(
                augmenters, stages_key="stages", priority_key=None
            )
        except TypeError as err:
            # Preserve the augmentation API's configuration error type.
            raise ValueError(str(err)) from err
        self.modules = []
        for spec in parsed.values():
            name = spec["name"]
            if name not in self._modules:
                raise ValueError(
                    f"Augmentation module not recognized: {name}. "
                    f"Must be one of {tuple(self._modules)}."
                )

            self.modules.append(self._modules[name](**spec["cfg"]))

        if not self.modules:
            raise ValueError("Must enable at least one augmentation module.")

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        """Augment the data products in one event.

        Parameters
        ----------
        data : dict
            Dictionary of event data products

        Returns
        -------
        dict
            Updated dictionary of augmented data products
        """
        # Classify every spatial product before resolving metadata. Product
        # participation is defined by the spatial contract, never by a single
        # concrete tensor class.
        geometric_modules = [module for module in self.modules if module.geometric]
        spatial = discover_spatial_products(data) if geometric_modules else {}

        meta_keys = []
        meta = None
        for key, value in data.items():
            candidate = None
            if isinstance(value, Meta):
                meta_keys.append(key)
                candidate = value
            elif key in spatial:
                candidate = getattr(spatial[key].product, "meta", None)
            elif not geometric_modules and isinstance(value, TensorData):
                # Feature-only augmentation retains the historical metadata
                # discovery path without treating this as spatial support.
                candidate = value.meta

            if candidate is not None:
                if meta is None:
                    meta = candidate
                elif meta != candidate:
                    raise ValueError("Metadata should be shared by all data products.")

        if meta is None:
            if spatial:
                raise ValueError(
                    "Spatial augmentation requires image metadata for every event."
                )
            return data
        for module in geometric_modules:
            module.validate_spatial(spatial)
        augment_keys = [*spatial, *meta_keys]

        # Preserve the original frame while threading updated metadata forward
        context = {"original_meta": self.copy_meta(meta), "spatial": spatial}
        for module in self.modules:
            data, meta = module(data, meta, augment_keys, context)
            context["meta"] = meta

        return data

    @staticmethod
    def copy_meta(meta: Meta) -> Meta:
        """Return a detached copy of the metadata.

        Parameters
        ----------
        meta : Meta
            Metadata object to copy

        Returns
        -------
        Meta
            Detached metadata copy
        """
        return Meta(
            lower=meta.lower.copy(),
            upper=meta.upper.copy(),
            size=meta.size.copy(),
            count=meta.count.copy(),
        )
