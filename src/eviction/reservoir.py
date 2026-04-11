from .base import EvictionPolicy
import numpy as np


class ReservoirEviction(EvictionPolicy):

    def apply(self, buffer, new_item, max_size):

        if len(buffer) < max_size:
            buffer.append(new_item)
        else:
            idx = np.random.randint(0, len(buffer))
            buffer[idx] = new_item

        return buffer