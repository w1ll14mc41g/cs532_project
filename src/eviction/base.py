from abc import ABC, abstractmethod


class EvictionPolicy(ABC):

    @abstractmethod
    def apply(self, buffer, new_item, max_size):
        """
        buffer: current list
        new_item: incoming sample
        max_size: buffer limit
        """
        pass