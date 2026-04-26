import copy
from concurrent.futures import ThreadPoolExecutor

class VectorEnv:
    """
    轻量级的多线程并行环境封装器 (Vectorized Environment Wrapper)
    用于并行执行多个 AirLineEnv_Graph 的 reset 和 step 操作。
    """
    def __init__(self, make_env_fn, num_envs=4, max_workers=None):
        """
        Args:
            make_env_fn: 一个函数，返回一个新的实例化的环境对象
            num_envs: 并行环境的数量
            max_workers: 线程池大小
        """
        self.num_envs = num_envs
        self.envs = [make_env_fn(i) for i in range(num_envs)]
        self.executor = ThreadPoolExecutor(max_workers=max_workers if max_workers else num_envs)

    def reset_all(self, randomize_duration=False, randomize_workers=False):
        """
        并行复位所有环境
        """
        def _reset(env):
            return env.reset(randomize_duration=randomize_duration, randomize_workers=randomize_workers)
        
        results = list(self.executor.map(_reset, self.envs))
        return results

    def step_all(self, actions):
        """
        并行步进所有环境
        Args:
            actions: 长度为 num_envs 的动作列表
        Returns:
            next_states, rewards, dones, infos 的元组列表
        """
        def _step(args):
            env, action = args
            # 若环境已结束，需传入特定的占位动作或者在此处跳过，
            # 这里的假设是上层逻辑如果遇到 done，会处理对应的环境逻辑。
            if action is None:
                # 环境处于停滞或死锁，不进行物理步进，返回最后状态
                return env.get_state_snapshot(), 0.0, True, {}
            return env.step(action)
            
        args_list = zip(self.envs, actions)
        results = list(self.executor.map(_step, args_list))
        
        next_states = [r[0] for r in results]
        rewards = [r[1] for r in results]
        dones = [r[2] for r in results]
        infos = [r[3] for r in results]
        
        return next_states, rewards, dones, infos

    def get_masks_all(self):
        """
        并行获取所有环境的 masks
        """
        def _get_masks(env):
            return env.get_masks()
            
        results = list(self.executor.map(_get_masks, self.envs))
        return results

    def try_wait_for_resources_all(self):
        def _wait(env):
            return env.try_wait_for_resources()
        return list(self.executor.map(_wait, self.envs))

    def get_state_snapshot_all(self):
        def _snap(env):
            return env.get_state_snapshot()
        return list(self.executor.map(_snap, self.envs))

    def close(self):
        self.executor.shutdown(wait=True)
