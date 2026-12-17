"""Base entity: entity naming, the per-entry service device and dispatcher updates.

Every NeuralBridge entity (the conversation agent and all sensors) belongs to
one service device per config entry and takes its name from a translation
key (``has_entity_name``).  Entities that set ``_update_signal`` write their
state whenever that dispatcher signal fires for their entry.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from homeassistant.core import callback
from homeassistant.helpers.device_registry import DeviceEntryType, DeviceInfo
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.helpers.entity import Entity

from .const import DOMAIN
from .runtime_data import get_runtime_data

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigEntry

DEVICE_NAME = "NeuralBridge"
MANUFACTURER = "NeuralBridge"
MODEL = "AI conversation router"


def build_device_info(entry: ConfigEntry) -> DeviceInfo:
    """Return the service device that groups all of *entry*'s entities.

    Args:
        entry: A NeuralBridge config entry.

    Returns:
        Device info for one ``DeviceEntryType.SERVICE`` device per entry.  The
        software version comes from the runtime data (the manifest version).
    """
    data = get_runtime_data(entry)
    return DeviceInfo(
        identifiers={(DOMAIN, entry.entry_id)},
        entry_type=DeviceEntryType.SERVICE,
        name=DEVICE_NAME,
        manufacturer=MANUFACTURER,
        model=MODEL,
        sw_version=data.sw_version if data else None,
    )


class NeuralBridgeEntity(Entity):
    """Common base for NeuralBridge entities.

    Subclasses set ``_attr_translation_key`` (or leave the name ``None`` for the
    device's main entity) and optionally ``_update_signal``: a dispatcher signal
    template with an ``{entry_id}`` field.
    """

    _attr_has_entity_name = True
    _attr_should_poll = False
    _update_signal: str | None = None

    def __init__(self, config_entry: ConfigEntry, unique_id_suffix: str | None = None) -> None:
        """Set the unique ID and device info.

        Args:
            config_entry: The entity's config entry.
            unique_id_suffix: Appended to the entry ID as ``<entry_id>_<suffix>``;
                ``None`` uses the bare entry ID.  Existing unique IDs must not change.
        """
        self._config_entry = config_entry
        self._attr_unique_id = (
            f"{config_entry.entry_id}_{unique_id_suffix}"
            if unique_id_suffix is not None
            else config_entry.entry_id
        )
        self._attr_device_info = build_device_info(config_entry)

    async def async_added_to_hass(self) -> None:
        """Subscribe to the entity's update signal, if it has one."""
        await super().async_added_to_hass()
        if self._update_signal is None:
            return
        signal = self._update_signal.format(entry_id=self._config_entry.entry_id)
        self.async_on_remove(async_dispatcher_connect(self.hass, signal, self._handle_update))

    @callback
    def _handle_update(self) -> None:
        """Write the new state after a dispatcher update."""
        self.async_write_ha_state()
