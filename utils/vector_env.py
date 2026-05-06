import copy
from concurrent.futures import ThreadPoolExecutor

class VectorEnv:
    """
    同步向量化环境封装器 (Synchronous Dummy Vectorized Environment Wrapper)
    为了最大化 PyTorch 的 C++ 底层多线程矩阵运算性能，这里特意放弃了 Python 的 ThreadPoolExecutor，
    以彻底消除 GIL 争用导致的上下文切换开销，使得基于原生 O(1) 内存复用的 env.step() 极速串行运行。
    """
    def __init__(self, make_env_fn, num_envs=4, max_workers=None):
        """
        Args:
            make_env_fn: 一个函数，返回一个新的实例化的环境对象
            num_envs: 并行环境的数量
            max_workers: 废弃参数，仅为保持接口向下兼容
        """
        self.num_envs = num_envs
        self.envs = [make_env_fn(i) for i in range(num_envs)]

    def reset_all(self, randomize_duration=False, randomize_workers=False):
        """
        同步复位所有环境
        """
        results = [env.reset(randomize_duration=randomize_duration, randomize_workers=randomize_workers) for env in self.envs]
        return results

    def step_all(self, actions):
        """
        同步步进所有环境
        Args:
            actions: 长度为 num_envs 的动作列表
        Returns:
            next_states, rewards, dones, infos 的元组列表
        """
        results = []
        for i, action in enumerate(actions):
            if action is None:
                # 环境处于停滞或死锁，不进行物理步进，返回最后状态
                results.append((self.envs[i].get_state_snapshot(), 0.0, True, {}))
            else:
                results.append(self.envs[i].step(action))
                
        next_states = [r[0] for r in results]
        rewards = [r[1] for r in results]
        dones = [r[2] for r in results]
        infos = [r[3] for r in results]
        
        return next_states, rewards, dones, infos

    def get_masks_all(self):
        """
        同步获取所有环境的 masks
        """
        return [env.get_masks() for env in self.envs]

    def try_wait_for_resources_all(self):
        return [env.try_wait_for_resources() for env in self.envs]

    def get_state_snapshot_all(self):
        return [env.get_state_snapshot() for env in self.envs]

    def close(self):
        # 无需关闭线程池
        pass
