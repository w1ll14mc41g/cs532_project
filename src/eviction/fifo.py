from .base import EvictionPolicy


class FIFOEviction(EvictionPolicy):

    def apply(self, buffer, new_item, max_size):

        if len(buffer) >= max_size:
            buffer.pop(0)

        buffer.append(new_item)
        return buffer