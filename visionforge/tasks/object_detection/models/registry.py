
"""
VisionForge - Object Detection Model Registry
=============================================

Purpose
-------
Provide a centralized registry for discovering,
registering, and instantiating object detection models.

Responsibilities
----------------
1. Register model specifications.
2. Associate models with adapter factories.
3. Prevent duplicate model registrations.
4. Discover models by architecture and backend.
5. Filter models by supported capabilities.
6. Instantiate model adapters on demand.
7. Provide structured model metadata to agents.

Design principles
-----------------
- Backend-independent model discovery.
- Lazy adapter initialization.
- Explicit model registration.
- No automatic model downloads.
- No GPU allocation during model registration.
- Separation of model discovery and model selection.

The registry does not train models or decide which
model is optimal for a particular dataset.
"""

from collections.abc import Callable
from dataclasses import dataclass

from .base import BaseModelAdapter

from .schemas import (
    ModelSpec,
    ModelOperation,
    DatasetFormat,
)


# ==========================================================
# 1. Registry Exceptions
# ==========================================================

class ModelRegistryError(RuntimeError):
    """
    Base exception for model registry operations.
    """

    pass


class DuplicateModelError(ModelRegistryError):
    """
    Raised when a model ID is already registered.
    """

    pass


class ModelNotFoundError(ModelRegistryError):
    """
    Raised when a requested model does not exist.
    """

    pass


class InvalidAdapterError(ModelRegistryError):
    """
    Raised when an adapter factory produces an
    incompatible model adapter.
    """

    pass


# ==========================================================
# 2. Adapter Factory Type
# ==========================================================

# A factory accepts a ModelSpec and returns a concrete
# implementation of BaseModelAdapter.
#
# A class such as YOLOAdapter can be used directly
# as a factory if its constructor accepts ModelSpec.

AdapterFactory = Callable[
    [ModelSpec],
    BaseModelAdapter,
]


# ==========================================================
# 3. Registered Model Entry
# ==========================================================

@dataclass(frozen=True, slots=True)
class RegisteredModel:
    """
    Store model metadata and its adapter factory.

    The entry does not contain model weights,
    checkpoints, or an initialized neural network.
    """

    spec: ModelSpec

    adapter_factory: AdapterFactory


# ==========================================================
# 4. Model Registry
# ==========================================================

class ModelRegistry:
    """
    Centralized registry of object detection models.

    Each registry instance maintains an independent
    collection of registered models.

    Model adapters are instantiated only when
    get_adapter() is called.
    """

    def __init__(self):

        # Internal mapping:
        #
        # model_id -> RegisteredModel
        #
        # Example:
        # "yolo11n" -> RegisteredModel(...)

        self._models: dict[
            str,
            RegisteredModel,
        ] = {}

    # ------------------------------------------------------
    # Model ID Normalization
    # ------------------------------------------------------

    @staticmethod
    def _normalize_model_id(
        model_id: str,
    ) -> str:
        """
        Normalize model identifiers for lookup.

        Model identifiers are case-insensitive.
        """

        if not isinstance(model_id, str):

            raise TypeError(
                "Model ID must be a string"
            )

        normalized = model_id.strip().lower()

        if not normalized:

            raise ValueError(
                "Model ID cannot be empty"
            )

        return normalized

    # ======================================================
    # 5. Model Registration
    # ======================================================

    def register(
        self,
        spec: ModelSpec,
        adapter_factory: AdapterFactory,
    ) -> None:
        """
        Register a model specification and adapter factory.

        Registration does not instantiate the adapter
        or load any model weights.

        Duplicate model identifiers are rejected.
        """

        if not isinstance(spec, ModelSpec):

            raise TypeError(
                "spec must be a ModelSpec instance"
            )

        if not callable(adapter_factory):

            raise TypeError(
                "Adapter factory must be callable"
            )

        model_id = self._normalize_model_id(
            spec.model_id
        )

        if model_id in self._models:

            raise DuplicateModelError(
                f"Model '{model_id}' is already registered"
            )

        # Store a consistent normalized model identifier.
        normalized_spec = spec.model_copy(
            update={
                "model_id": model_id,
            }
        )

        self._models[model_id] = RegisteredModel(
            spec=normalized_spec,
            adapter_factory=adapter_factory,
        )

    # ======================================================
    # 6. Model Removal
    # ======================================================

    def unregister(
        self,
        model_id: str,
    ) -> ModelSpec:
        """
        Remove a model registration.

        This does not delete pretrained weights,
        checkpoints, or experiment artifacts.
        """

        model_id = self._normalize_model_id(
            model_id
        )

        if model_id not in self._models:

            raise ModelNotFoundError(
                f"Model '{model_id}' is not registered"
            )

        entry = self._models.pop(model_id)

        return entry.spec

    # ======================================================
    # 7. Model Existence
    # ======================================================

    def contains(
        self,
        model_id: str,
    ) -> bool:
        """
        Check whether a model is registered.
        """

        model_id = self._normalize_model_id(
            model_id
        )

        return model_id in self._models

    @property
    def num_models(self) -> int:
        """
        Return the number of registered models.
        """

        return len(self._models)

    # ======================================================
    # 8. Model Entry Lookup
    # ======================================================

    def _get_entry(
        self,
        model_id: str,
    ) -> RegisteredModel:
        """
        Retrieve an internal registry entry.
        """

        model_id = self._normalize_model_id(
            model_id
        )

        if model_id not in self._models:

            available_models = ", ".join(
                sorted(self._models)
            )

            if not available_models:

                available_models = "none"

            raise ModelNotFoundError(
                f"Model '{model_id}' is not registered. "
                f"Available models: {available_models}"
            )

        return self._models[model_id]

    # ======================================================
    # 9. Model Specification Lookup
    # ======================================================

    def get_spec(
        self,
        model_id: str,
    ) -> ModelSpec:
        """
        Retrieve model metadata without initializing
        the corresponding model adapter.
        """

        return self._get_entry(
            model_id
        ).spec

    # ======================================================
    # 10. Model Adapter Initialization
    # ======================================================

    def get_adapter(
        self,
        model_id: str,
    ) -> BaseModelAdapter:
        """
        Instantiate a registered model adapter.

        A new adapter is created for every call.
        Adapter instances are not cached.

        The returned adapter must implement the
        BaseModelAdapter interface.
        """

        entry = self._get_entry(
            model_id
        )

        # Instantiate the adapter only when requested.
        adapter = entry.adapter_factory(
            entry.spec
        )

        # Verify that the factory returned a valid adapter.
        if not isinstance(
            adapter,
            BaseModelAdapter,
        ):

            raise InvalidAdapterError(
                f"Factory for '{entry.spec.model_id}' "
                f"did not return a BaseModelAdapter"
            )

        # Prevent factories from returning an adapter
        # associated with a different specification.
        if adapter.spec != entry.spec:

            raise InvalidAdapterError(
                f"Adapter specification mismatch for "
                f"'{entry.spec.model_id}'"
            )

        return adapter

    # ======================================================
    # 11. Model Discovery and Filtering
    # ======================================================

    def list_models(
        self,
        architecture: str | None = None,
        backend: str | None = None,
        dataset_format: DatasetFormat | None = None,
        required_operations: tuple[
            ModelOperation, ...
        ] = (),
        pretrained_only: bool = False,
    ) -> tuple[ModelSpec, ...]:
        """
        List registered models matching the filters.

        All supplied filters must be satisfied.

        Filtering uses metadata only and does not
        initialize model adapters.
        """

        results = []

        for entry in self._models.values():

            spec = entry.spec

            # Filter by model architecture.
            if architecture is not None:

                if (
                    spec.architecture.strip().lower()
                    != architecture.strip().lower()
                ):

                    continue

            # Filter by training backend.
            if backend is not None:

                if (
                    spec.backend.strip().lower()
                    != backend.strip().lower()
                ):

                    continue

            # Filter by required dataset format.
            if dataset_format is not None:

                if (
                    spec.dataset_format
                    != dataset_format
                ):

                    continue

            # Ensure all required operations are supported.
            supported_operations = set(
                spec.capabilities.supported_operations
            )

            if not set(
                required_operations
            ).issubset(supported_operations):

                continue

            # Require registered pretrained weights
            # when requested.
            if pretrained_only:

                if not (
                    spec.capabilities
                    .supports_pretrained_weights
                    and spec.pretrained_weights
                ):

                    continue

            results.append(spec)

        # Deterministic ordering makes registry
        # outputs easier to compare and test.
        return tuple(
            sorted(
                results,
                key=lambda spec: spec.model_id,
            )
        )

    # ======================================================
    # 12. Model Description
    # ======================================================

    def describe_model(
        self,
        model_id: str,
    ) -> dict:
        """
        Return JSON-compatible metadata for one model.

        This method is intended for future agent tools
        such as describe_model.
        """

        spec = self.get_spec(
            model_id
        )

        return spec.model_dump(
            mode="json"
        )

    # ======================================================
    # 13. Agent-facing Registry Summary
    # ======================================================

    def to_summary(
        self,
        architecture: str | None = None,
        backend: str | None = None,
        dataset_format: DatasetFormat | None = None,
        required_operations: tuple[
            ModelOperation, ...
        ] = (),
        pretrained_only: bool = False,
    ) -> dict:
        """
        Generate a structured model catalog.

        The result contains model metadata only,
        without model instances or adapter factories.
        """

        models = self.list_models(
            architecture=architecture,
            backend=backend,
            dataset_format=dataset_format,
            required_operations=required_operations,
            pretrained_only=pretrained_only,
        )

        return {
            "total_registered_models": (
                self.num_models
            ),

            "matched_models": len(models),

            "models": [
                spec.model_dump(mode="json")
                for spec in models
            ],
        }


# ==========================================================
# 14. Default Registry
# ==========================================================

# The default registry is intentionally empty.
#
# Concrete model adapters will be registered after
# their implementations are available.
#
# This avoids advertising unsupported models and
# prevents circular imports between the registry
# and backend-specific adapter modules.

default_registry = ModelRegistry()
