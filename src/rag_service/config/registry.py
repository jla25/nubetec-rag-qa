"""Generic registry that maps a provider name to a builder function."""

from collections.abc import Callable
from typing import Generic, TypeVar

from rag_service.config.settings import Settings
from rag_service.domain.errors import ConfigurationError

T = TypeVar("T")
Builder = Callable[[Settings], T]


class ProviderRegistry(Generic[T]):
    """Knows which providers exist for one kind of component and how to build them."""

    def __init__(self, kind: str) -> None:
        self._kind = kind
        self._builders: dict[str, Builder[T]] = {}
        self._planned: set[str] = set()

    def register(self, name: str, builder: Builder[T]) -> None:
        """Register an implemented provider."""
        if name in self._builders or name in self._planned:
            raise ValueError(f"{self._kind} provider '{name}' is already registered")
        self._builders[name] = builder

    def declare_planned(self, name: str) -> None:
        """Declare a provider that is known but not implemented yet."""
        if name in self._builders or name in self._planned:
            raise ValueError(f"{self._kind} provider '{name}' is already registered")
        self._planned.add(name)

    def available(self) -> list[str]:
        """Names of the implemented providers."""
        return sorted(self._builders)

    def build(self, name: str, settings: Settings) -> T:
        """Build the provider called `name`, or fail with a clear message."""
        if name in self._builders:
            return self._builders[name](settings)
        options = ", ".join(self.available()) or "none yet"
        if name in self._planned:
            raise ConfigurationError(
                f"{self._kind} provider '{name}' is planned but not implemented. Available: {options}"
            )
        raise ConfigurationError(f"Unknown {self._kind} provider '{name}'. Available: {options}")
