import torch
import numpy as np
from typing import Tuple, Any

class ActionMasker:
    """
    负责计算航空装配线强化学习环境的动作掩码 (Action Mask)。
    支持基于矩阵乘法点积的高吞吐量向量化算法，并植入影子防 Bug 对齐校验。
    """
    def __init__(self, env: Any):
        self.env = env
        
    def get_masks(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        生成动作掩码，融合影子校验模式。
        """
        env = self.env
        from configs import configs
        
        # 1. Worker Queue 拥堵判定与可用性掩码
        enable_queue_mask = getattr(configs, 'enable_worker_queue_mask', False)
        max_ratio = getattr(configs, 'max_worker_queue_ratio', 10.0)
        
        if enable_queue_mask:
            queue_limit = max_ratio * env.mean_task_time
            worker_queue_durations = np.maximum(0.0, env.worker_free_time - env.current_time)
            queue_timeout = worker_queue_durations > queue_limit
            queue_ok = ~queue_timeout
        else:
            queue_ok = np.ones(env.num_workers, dtype=bool)
            
        # 2. 向量化极速动作掩码计算
        task_mask_v, station_mask_v, worker_mask_v = self._get_masks_vectorized(queue_ok)
        
        # 3. 双路影子比对强校验 (防 Bug 护盾)
        if getattr(configs, 'enable_shadow_mask_verification', True):
            task_mask_l, station_mask_l, worker_mask_l = self._get_masks_legacy(queue_ok)
            
            # 使用 assert 验证绝对一致性
            assert torch.equal(task_mask_v, task_mask_l), \
                f"🚨 [Mask Alignment Error] Task Mask 向量化不一致！\n向量化: {task_mask_v}\n旧循环: {task_mask_l}"
            assert torch.equal(station_mask_v, station_mask_l), \
                f"🚨 [Mask Alignment Error] Station Mask 向量化不一致！\n向量化: {station_mask_v}\n旧循环: {station_mask_l}"
            assert torch.equal(worker_mask_v, worker_mask_l), \
                f"🚨 [Mask Alignment Error] Worker Mask 向量化不一致！\n向量化: {worker_mask_v}\n旧循环: {worker_mask_l}"
                
        return task_mask_v, station_mask_v, worker_mask_v

    def _get_masks_vectorized(self, queue_ok: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        基于 NumPy 矩阵广播与矩阵点积的向量化极速动作掩码校验算法
        """
        env = self.env
        from configs import configs
        max_slots = getattr(configs, 'max_slots_per_station', 3)
        
        # 初始化默认都是 Masked (True)
        task_mask_np = np.ones(env.num_tasks, dtype=bool)
        station_mask_np = np.ones((env.num_tasks, env.num_stations), dtype=bool)
        
        ready_indices = np.where(env.task_status == 1)[0]
        if len(ready_indices) == 0:
            return (
                torch.tensor(task_mask_np, dtype=torch.bool),
                torch.tensor(station_mask_np, dtype=torch.bool),
                torch.tensor(~queue_ok, dtype=torch.bool)
            )
            
        free_skills = env.worker_skill_matrix.numpy()
        free_locks = env.worker_locks
        
        # [Dynamic Events] 排除物料延迟到达的工序
        if hasattr(env, 'task_material_ready'):
            ready_indices = np.array([t for t in ready_indices if env.task_material_ready[t] <= env.current_time + 1e-5])
            if len(ready_indices) == 0:
                return (
                    torch.tensor(task_mask_np, dtype=torch.bool),
                    torch.tensor(station_mask_np, dtype=torch.bool),
                    torch.tensor(~queue_ok, dtype=torch.bool)
                )
                
        # 1. 向量化计算前驱任务所能赋予的最小站位 min_stations
        min_stations = np.zeros(len(ready_indices), dtype=int)
        for idx, t in enumerate(ready_indices):
            preds = env.predecessors[t]
            if len(preds) > 0:
                min_stations[idx] = max([env.task_station_map.get(p, -1) for p in preds], default=0)
                
        fixed = env.fixed_stations[ready_indices]
        max_allowed = env.max_allowed_stations[ready_indices]
        
        # 2. 产生站位合法区间掩码: [len(ready_indices), num_stations]
        stations = np.arange(env.num_stations)[None, :]
        in_range_normal = (stations >= min_stations[:, None]) & (stations <= max_allowed[:, None])
        in_range_fixed = (stations == fixed[:, None])
        station_in_range = np.where(fixed[:, None] != -1, in_range_fixed, in_range_normal)
        
        # 3. 判定工位槽位容量可用性: [num_stations]
        slots_avail = np.array([
            len(env.station_task_finish_times[s]) < (env.station_available_slots[s] if hasattr(env, 'station_available_slots') else max_slots)
            for s in range(env.num_stations)
        ], dtype=bool)
        
        # 4. 基于矩阵乘法计算各 Ready 工序在各 Station 上满足条件的可用工人数
        req_skills = env.task_static_feat[ready_indices, 1].long().numpy()
        req_demands = env.task_static_feat[ready_indices, 2].long().numpy()
        
        # skills_mask: [num_workers, len(ready_indices)]
        skills_mask = free_skills[:, req_skills] > 0.5
        
        # lock_compat: [num_workers, num_stations]
        lock_compat = (free_locks[:, None] == 0) | (free_locks[:, None] == np.arange(env.num_stations) + 1)
        
        # compat_and_queue: [num_workers, num_stations]
        compat_and_queue = lock_compat & queue_ok[:, None]
        
        # 点积矩阵乘法，获取 [len(ready_indices), num_stations]
        avail_count = skills_mask.T.astype(int) @ compat_and_queue.astype(int)
        
        # 5. 校验工人数与物理容量约束
        valid_pair = station_in_range & slots_avail[None, :] & (avail_count >= req_demands[:, None])
        
        # 6. 装填掩码
        station_mask_np[ready_indices, :] = ~valid_pair
        task_mask_np[ready_indices] = ~np.any(valid_pair, axis=1)
        
        worker_mask = torch.tensor(~queue_ok, dtype=torch.bool)
        task_mask = torch.tensor(task_mask_np, dtype=torch.bool)
        station_mask = torch.tensor(station_mask_np, dtype=torch.bool)
        
        return task_mask, station_mask, worker_mask

    def _get_masks_legacy(self, queue_ok: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        旧版基于 CPU for 双重循环的动作掩码计算逻辑 (用作影子校验对齐基准)
        """
        env = self.env
        from configs import configs
        max_slots = getattr(configs, 'max_slots_per_station', 3)
        
        worker_mask = torch.tensor(~queue_ok, dtype=torch.bool)
        
        task_mask = torch.ones(env.num_tasks, dtype=torch.bool)
        station_mask = torch.ones((env.num_tasks, env.num_stations), dtype=torch.bool)
        
        ready_indices = np.where(env.task_status == 1)[0]
        free_skills = env.worker_skill_matrix.numpy() 
        free_locks = env.worker_locks
        
        for t in ready_indices:
            if hasattr(env, 'task_material_ready') and env.task_material_ready[t] > env.current_time + 1e-5:
                continue

            min_station = 0
            for p in env.predecessors[t]:
                p_s = env.task_station_map.get(p, -1)
                if p_s != -1:
                    min_station = max(min_station, p_s)
            
            fixed = env.fixed_stations[t]
            req_skill = int(env.task_static_feat[t, 1].item())
            req_demand = int(env.task_static_feat[t, 2].item())
            
            valid_stations = False
            max_station = env.max_allowed_stations[t]
            station_range = [fixed] if fixed != -1 else list(range(min_station, min(env.num_stations, max_station + 1)))
            has_skill = free_skills[:, req_skill] > 0.5
            
            for s in station_range:
                if s < 0 or s >= env.num_stations: continue
                allowed_slots = env.station_available_slots[s] if hasattr(env, 'station_available_slots') else max_slots
                if len(env.station_task_finish_times[s]) >= allowed_slots:
                    continue 

                compatible_lock = (free_locks == 0) | (free_locks == s + 1)
                avail = np.sum(compatible_lock & has_skill & queue_ok)
                
                if avail >= req_demand:
                    station_mask[t, s] = False
                    valid_stations = True
            
            if valid_stations:
                task_mask[t] = False
                
        return task_mask, station_mask, worker_mask
