import torch
from torch import nn
import torch.nn.functional as F


class GradRecord:

    def __init__(self, num_tasks, shared_parameters):
        self.num_tasks = num_tasks
        self.accumulated_grads = None
        self.shared_parameters = list(shared_parameters)
        self.counter = 0

    def add(self, task_losses):
        task_grads = []
        for loss in task_losses:
            grads = torch.autograd.grad(
                loss,
                self.shared_parameters,
                retain_graph=True,
                create_graph=True
            )
            grad_vector = torch.cat([g.contiguous().view(-1) for g in grads if g is not None])
            task_grads.append(grad_vector.detach())
        if self.accumulated_grads is None:
            grad_dim = task_grads[0].numel()
            # 直接跟随梯度所在设备
            self.accumulated_grads = torch.zeros(self.num_tasks, grad_dim, device=task_grads[0].device)
        for i, g in enumerate(task_grads):
            self.accumulated_grads[i] += g
        self.counter += 1


    def reset(self):
        self.accumulated_grads = None
        self.counter = 0

    def get(self, average=True):
        """返回 [N, grad_dim] 的任务梯度矩阵"""
        if self.counter == 0:
            return None
        return self.accumulated_grads / self.counter if average else self.accumulated_grads

    def cosine_similarity_matrix(self, average=True):
        """
        计算任务之间两两余弦相似度，返回 [N, N] 矩阵
        """
        grads = self.get(average=average)  # [N, grad_dim]
        if grads is None:
            return None
        # 单位化
        normed = F.normalize(grads, p=2, dim=1)
        # 相似度矩阵 = normed @ normed^T
        cos_sim_mat = torch.matmul(normed, normed.T)
        N = cos_sim_mat.shape[0]
        pair_sims = cos_sim_mat[torch.triu(torch.ones(N, N), diagonal=1) == 1]
        # return C12, C13, C23
        return pair_sims
