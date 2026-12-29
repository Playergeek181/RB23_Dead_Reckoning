import torch

torch.set_num_threads(2)  # tiny ops: 16-thread oversubscription is ~45x slower
