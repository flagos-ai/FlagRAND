from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from triton.runtime.driver import driver

from flagrand.runtime.specialization import bind_specialization, find_matching_entry, value_tokens


@dataclass
class _ModernEntry:
    compiled: Any
    device: int
    binder: Any
    specialization: tuple[object, ...]
    parsed_options: object
    value_tokens: tuple[tuple[object, ...], ...]
    launch_metadata: object


class MetaXKernelLauncher:
    """Cache MACA Triton kernels and launch their compiled binary directly."""

    def __init__(
        self,
        kernel: Any,
        *,
        constexpr_names: tuple[str, ...],
        option_names: tuple[str, ...] = ("num_warps",),
        max_entries: int = 32,
    ) -> None:
        self._kernel = kernel
        self._constexpr_names = constexpr_names
        self._option_names = option_names
        self._max_entries = max_entries
        self._entries: OrderedDict[object, Any] = OrderedDict()
        self._modern_entries: list[_ModernEntry] = []
        self._modern_keyed: OrderedDict[object, _ModernEntry] = OrderedDict()

    def launch(
        self,
        grid: int | tuple[int, ...],
        args: tuple[object, ...],
        constexpr_values: tuple[object, ...],
        option_values: tuple[object, ...],
        *,
        specialization_key: object | None = None,
    ) -> Any:
        grid3 = _normalize_grid(grid)
        if hasattr(self._kernel, "device_caches"):
            return self._launch_modern(grid3, args, constexpr_values, option_values, specialization_key)
        del specialization_key
        kwargs = dict(zip(self._constexpr_names, constexpr_values))
        kwargs.update(zip(self._option_names, option_values))

        if not hasattr(self._kernel, "binder"):
            return self._kernel[grid3](*args, **kwargs)

        if self._kernel.binder is None:
            self._kernel.create_binder()

        kwargs["debug"] = getattr(self._kernel, "debug", False)
        _, sig_and_spec, bound_constexprs, non_constexpr_values, excess_kwargs = self._kernel.binder(
            *args,
            **kwargs,
        )

        device = driver.active.get_current_device()
        key = (
            device,
            tuple(sig_and_spec),
            tuple(bound_constexprs),
            tuple(sorted(excess_kwargs.items())),
        )
        compiled = self._entries.get(key)
        if compiled is None:
            compiled = self._kernel[grid3](*args, **kwargs)
            compiled._init_handles()
            self._entries[key] = compiled
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
            return compiled

        self._entries.move_to_end(key)
        stream = driver.active.get_current_stream(device)
        launch_metadata = compiled.launch_metadata(grid3, stream, *non_constexpr_values)
        compiled.run(
            grid3[0],
            grid3[1],
            grid3[2],
            stream,
            compiled.function,
            compiled.packed_metadata,
            launch_metadata,
            compiled.launch_enter_hook,
            compiled.launch_exit_hook,
            *non_constexpr_values,
        )
        return compiled

    def _launch_modern(
        self,
        grid3: tuple[int, int, int],
        args: tuple[object, ...],
        constexpr_values: tuple[object, ...],
        option_values: tuple[object, ...],
        specialization_key: object | None,
    ) -> Any:
        values = args + constexpr_values
        entry = self._modern_keyed.get(specialization_key) if specialization_key is not None else None
        if entry is None:
            entry = find_matching_entry(self._modern_entries, values, self._option_names, option_values)
        if entry is not None:
            if specialization_key is not None:
                self._modern_keyed[specialization_key] = entry
                self._modern_keyed.move_to_end(specialization_key)
                while len(self._modern_keyed) > self._max_entries:
                    self._modern_keyed.popitem(last=False)
            compiled = entry.compiled
            stream = driver.active.get_current_stream(entry.device)
            compiled.run(
                grid3[0],
                grid3[1],
                grid3[2],
                stream,
                compiled.function,
                compiled.packed_metadata,
                entry.launch_metadata,
                None,
                None,
                *values,
            )
            return compiled

        kwargs = dict(zip(self._constexpr_names, constexpr_values))
        kwargs.update(zip(self._option_names, option_values))
        compiled = self._kernel[grid3](*args, **kwargs)
        if compiled is None:
            return compiled
        device = driver.active.get_current_device()
        stream = driver.active.get_current_stream(device)
        compiled._init_handles()
        binder = self._kernel.device_caches[device][4]
        specialization, parsed_options = bind_specialization(binder, values, self._option_names, option_values)
        entry = _ModernEntry(
            compiled=compiled,
            device=device,
            binder=binder,
            specialization=specialization,
            parsed_options=parsed_options,
            value_tokens=value_tokens(values),
            launch_metadata=compiled.launch_metadata(grid3, stream, *values),
        )
        self._modern_entries.insert(0, entry)
        del self._modern_entries[self._max_entries :]
        if specialization_key is not None:
            self._modern_keyed[specialization_key] = entry
            self._modern_keyed.move_to_end(specialization_key)
            while len(self._modern_keyed) > self._max_entries:
                self._modern_keyed.popitem(last=False)
        return compiled


def _normalize_grid(grid: int | tuple[int, ...]) -> tuple[int, int, int]:
    if isinstance(grid, int):
        return (grid, 1, 1)
    if not 1 <= len(grid) <= 3:
        raise ValueError(f"Triton grid must have one to three dimensions, got {grid!r}")
    return (grid[0], grid[1] if len(grid) > 1 else 1, grid[2] if len(grid) > 2 else 1)


__all__ = ["MetaXKernelLauncher"]
