"""Primitive 2.2: Zero-Copy Dual-Adapter Hot-Swap (`HotSwapLoRALinear`, `DualAdapterManager`)."""

from sg_infer.engine.adapters.hotswap_lora import (
    DEFAULT_TARGET_MODULES,
    HOTSWAP_SLA_MS,
    SLOT_TO_NAMESPACE,
    VALID_KV_NAMESPACES,
    AdapterSlot,
    DualAdapterManager,
    HotSwapLoRALinear,
    KVNamespace,
    NamespaceKVCachePool,
)

__all__ = [
    "AdapterSlot",
    "DEFAULT_TARGET_MODULES",
    "DualAdapterManager",
    "HOTSWAP_SLA_MS",
    "HotSwapLoRALinear",
    "KVNamespace",
    "NamespaceKVCachePool",
    "SLOT_TO_NAMESPACE",
    "VALID_KV_NAMESPACES",
]
