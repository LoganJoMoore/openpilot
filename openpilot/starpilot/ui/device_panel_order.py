"""Row order of the comma 3 Device page; kept out of runtime_app.py for its size limit."""


def move_cabin_and_regulatory_last(panel, items: list) -> None:
  """Move the cabin row (after Pair) and the regulatory row (two above Power Off) to the end of the page."""
  if panel._power_off_btn in items and panel._pair_device_btn in items:
    power_index = items.index(panel._power_off_btn)
    pair_index = items.index(panel._pair_device_btn)
    if power_index >= 2 and pair_index + 1 < len(items):
      cabin, regulatory = items[pair_index + 1], items[power_index - 2]
      if len({panel._power_off_btn, panel._pair_device_btn, cabin, regulatory}) == 4:
        for item in (cabin, regulatory):
          items.remove(item)
        items.extend((cabin, regulatory))


def order_device_page(panel, items: list) -> None:
  """Reboot/Power Off first; cabin and regulatory rows last."""
  move_cabin_and_regulatory_last(panel, items)
  if panel._power_off_btn in items:
    items.insert(0, items.pop(items.index(panel._power_off_btn)))
