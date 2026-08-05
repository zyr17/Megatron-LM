# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ordered sequence with indexed item lookup."""

from collections.abc import Iterator
from typing import Generic, TypeVar

T = TypeVar("T")


class IndexedOrder(Generic[T]):
    """Insertion order with constant-time successor lookup by item."""

    def __init__(self) -> None:
        """Create an empty indexed order."""
        self._items: list[T] = []
        self._index_by_item: dict[T, int] = {}

    def append(self, item: T) -> None:
        """Append ``item`` to the order.

        Args:
            item: Item to append.

        Raises:
            ValueError: If ``item`` is already present in the order.
        """
        if item in self._index_by_item:
            raise ValueError("IndexedOrder does not support duplicate items.")
        self._index_by_item[item] = len(self._items)
        self._items.append(item)

    def __iter__(self) -> Iterator[T]:
        """Iterate over items in order."""
        return iter(self._items)

    def first_item(self) -> T | None:
        """Return the first item, if any."""
        return self._items[0] if self._items else None

    def next_item(self, item: T) -> T | None:
        """Return the item that follows ``item``, if any."""
        return self.item_at_offset(item, 1)

    def item_at_offset(self, item: T, offset: int) -> T | None:
        """Return the item ``offset`` positions after ``item``, if any."""
        index = self._index_by_item[item] + offset
        return self._items[index] if 0 <= index < len(self._items) else None

    def __contains__(self, item: object) -> bool:
        """Return whether ``item`` is present in this order."""
        return item in self._index_by_item
