from .base import EvictionPolicy
import numpy as np


class ReservoirEviction(EvictionPolicy):

    def __init__(self):
        self.count = 0 

    def apply(self, buffer, new_item, max_size):

        self.count += 1

        if len(buffer) < max_size:
            buffer.append(new_item)
        else:
            j = np.random.randint(0, self.count)
            if j < max_size:
                buffer[j] = new_item

        return buffer