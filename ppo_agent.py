# Cache flush stamp: 2026-05-23_14-55
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader
import math
import copy
import numpy as np
import gc
from contextlib import nullcontext
from typing import Tuple, List, Dict, Optional, Any
from torch_geometric.data import HeteroData
from configs import configs
try:
    from schedulefree import AdamWScheduleFree
except ImportError:
    AdamWScheduleFree = None

class PPOAgent:
    """
    PPO (Proximal Policy Optimization) 智能体。
    负责与 Environment 交互，收集轨迹，并更新 Strategy Network。
    """
    def __init__(self, model, lr, gamma, k_epochs, eps_clip, device, batch_size=4, total_timesteps=0):
        self.policy = model.to(device)
        
        from utils.gpu_graph_manager import GPUBatchGraphManager
        self.gpu_graph_manager = GPUBatchGraphManager(device)
        
        self.use_schedule_free = getattr(configs, 'use_schedule_free', False)
        
        # [SF Enhancement] 若未安装 schedulefree 库，强行降级为普通 AdamW 优化模式，防止后续发生 train()/eval() 调用崩溃
        if self.use_schedule_free and AdamWScheduleFree is None:
            print("WARNING: ScheduleFree is requested but the 'schedulefree' package is not installed. Falling back to default AdamW.")
            self.use_schedule_free = False
        
        if self.use_schedule_free and AdamWScheduleFree is not None:
            # [SF Enhancement] 动态调整预热期，设定为总更新步数的 5% (最小 100)
            warmup = getattr(configs, 'sf_warmup_steps', max(100, int(max(1, total_timesteps) * 0.05)))
            self.optimizer = AdamWScheduleFree(self.policy.parameters(), lr=lr, weight_decay=1e-4, warmup_steps=warmup)
        else:
            self.optimizer = torch.optim.AdamW(self.policy.parameters(), lr=lr, weight_decay=1e-4)
            
        self.use_ema = getattr(configs, 'use_ema', False)
        self.ema_decay = getattr(configs, 'ema_decay', 0.995)
        
        # [SF Enhancement] 自动覆盖 EMA 防止控制权冲突与冗余计算
        if self.use_schedule_free and self.use_ema:
            print("INFO: ScheduleFree 优化器已开启，自动从实例级禁用传统的 EMA 同步机制。")
            self.use_ema = False
            
        if self.use_ema:
            self.ema_policy = copy.deepcopy(self.policy).to(device)
            # 冻结 EMA 模型的梯度运算，它只作为旁观者接收指派
            for param in self.ema_policy.parameters():
                param.requires_grad = False
                
        self.lr = lr
        self.gamma = gamma          # 折扣因子
        self.k_epochs = k_epochs    # 每次 Update 的迭代轮数
        self.eps_clip = eps_clip    # PPO Clip参数 (e.g., 0.2)
        self.device = device
        self.batch_size = batch_size
        self.accumulation_steps = configs.accumulation_steps
        self.gae_lambda = configs.gae_lambda
        
        self.MseLoss = nn.MSELoss() 
        
        self.kl_early_stop = configs.kl_early_stop
        
        self.initial_lr = lr
        
        self.total_timesteps = max(1, total_timesteps)
        self.current_step = 0
        self.amp_device_type = self.device.type if isinstance(self.device, torch.device) else str(self.device)
        self.amp_enabled = self.amp_device_type == "cuda"
        self.scaler = torch.amp.GradScaler(self.amp_device_type, enabled=self.amp_enabled)
        
        # 自适应评估新旧策略差距 (KL散度) 的方法在 update 尾部变动 LR。

    def autocast_context(self):
        """返回与当前设备匹配的 AMP 上下文，CPU 路径默认禁用混合精度。"""
        if self.amp_enabled:
            return torch.amp.autocast(device_type=self.amp_device_type)
        return nullcontext()

    def clear_device_cache(self) -> None:
        """按当前设备清理缓存，降低连续 PPO 更新后的显存/内存残留风险。"""
        gc.collect()
        if self.amp_device_type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_memory_snapshot(self) -> Dict[str, float]:
        """返回当前设备显存快照，单位 GB；CPU 环境返回 0。"""
        if self.amp_device_type != "cuda" or not torch.cuda.is_available():
            return {"allocated_gb": 0.0, "reserved_gb": 0.0}
        return {
            "allocated_gb": torch.cuda.memory_allocated() / 1024**3,
            "reserved_gb": torch.cuda.memory_reserved() / 1024**3,
        }

    @staticmethod
    def compute_gae_returns(
        rewards: List[float],
        terminals: List[bool],
        values: List[Any],
        gamma: float,
        gae_lambda: float,
        truncated: Optional[List[bool]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算 GAE 优势和 Critic 目标回报。

        truncated 表示 rollout 边界；遇到 terminal 或 truncated 都重置递推，
        防止多个 APAL 环境轨迹拼接后优势估计跨边界泄漏。
        """
        if truncated is None or len(truncated) != len(rewards):
            truncated = [False] * len(rewards)

        value_tensor = torch.as_tensor(values, dtype=torch.float32)
        advantages: List[float] = []
        gae = 0.0
        next_value = 0.0

        for step in reversed(range(len(rewards))):
            if terminals[step] or truncated[step]:
                next_value = 0.0
                gae = 0.0

            delta = float(rewards[step]) + gamma * float(next_value) - float(value_tensor[step])
            gae = delta + gamma * gae_lambda * gae
            advantages.insert(0, gae)
            next_value = float(value_tensor[step])

        advantage_tensor = torch.tensor(advantages, dtype=torch.float32)
        return_tensor = advantage_tensor + value_tensor
        return advantage_tensor, return_tensor

    @staticmethod
    def compute_stable_log_ratio_and_ratio(
        current_logprob: torch.Tensor,
        old_logprob: torch.Tensor,
        clamp_abs: float = 20.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        计算 PPO log_ratio 与数值安全 ratio。

        不修改真实 current_logprob，只在 exp 前裁剪 log_ratio，避免极端概率比溢出。
        """
        log_ratio = current_logprob - old_logprob
        safe_log_ratio = torch.clamp(log_ratio, min=-clamp_abs, max=clamp_abs)
        ratio = torch.exp(safe_log_ratio)
        return log_ratio, safe_log_ratio, ratio

    @staticmethod
    def compute_value_loss(
        state_values: torch.Tensor,
        returns: torch.Tensor,
        old_values: Optional[torch.Tensor] = None,
        clip_range: float = 0.2,
    ) -> torch.Tensor:
        """
        计算 PPO value clipping loss。

        当 old_values 缺失时回退为普通 MSE，保持历史 Memory 兼容。
        """
        value_losses = (state_values - returns).pow(2)
        if old_values is None:
            return value_losses.mean()

        old_values = old_values.to(device=state_values.device, dtype=state_values.dtype)
        clipped_values = old_values + torch.clamp(state_values - old_values, -clip_range, clip_range)
        clipped_losses = (clipped_values - returns).pow(2)
        return torch.max(value_losses, clipped_losses).mean()

    def select_action(self, obs: HeteroData, mask_task: Optional[torch.Tensor] = None, mask_station_matrix: Optional[torch.Tensor] = None, mask_worker: Optional[torch.Tensor] = None, deterministic: bool = False, temperature: float = 1.0, is_eval: bool = False) -> Tuple[Tuple[int, int, List[int]], float, float, Optional[torch.Tensor]]:
        """
        选择动作 (Select Action)。
        
        Args:
            obs: 异构图观测数据 (HeteroData)
            mask_task: [N] Bool Tensor, True=Invalid
            mask_station_matrix: [N, S] Bool Tensor, True=Invalid
            mask_worker: [W] Bool Tensor, True=Invalid (Global)
            deterministic: 是否确定性选择 (ArgMax vs Sampling)
            temperature: 采样温度，T越小越贪婪，T越大越随机，忽略当 deterministic=True 时
            
        Returns:
            action_tuple: (task_id, station_id, team_indices_list)
            action_logprob: float
            state_value: float
            specific_station_mask: 用于 Memory 记录
        """
        no_mask = configs.ablation_no_mask
        
        if self.use_schedule_free:
            if is_eval:
                self.optimizer.eval()
            else:
                self.optimizer.train()
        
        # 决定当前激活的大脑 (Eval+EMA 时使用影子网络)
        if is_eval and getattr(self, 'use_ema', False) and hasattr(self, 'ema_policy'):
            active_policy = self.ema_policy
        else:
            active_policy = self.policy

        with torch.no_grad():
            with self.autocast_context():
                x_dict, global_context = active_policy(obs)
                
                # 使用安全的常量 -1e4（防止 FP16 下 -1e9/finfo 极小值在 autocast 期间溢出）
                mask_value = -1e4
                
                # ------------------
                # 1. 选择工序 (Select Task)
                # ------------------
                task_logits = active_policy.task_head(x_dict['task'], global_context, mask=mask_task if not no_mask else None)
            
            # [Robustness] 检查并处理 NaN
            if torch.isnan(task_logits).any():
                task_logits = torch.nan_to_num(task_logits, nan=mask_value)
            
            if deterministic:
                if mask_task is not None and not no_mask:
                    task_logits = task_logits.masked_fill(mask_task, mask_value)
                task_action = torch.argmax(task_logits)
                task_logprob = torch.tensor(0.0).to(self.device)
            else:
                if mask_task is not None and not no_mask:
                     task_logits = task_logits.masked_fill(mask_task, mask_value)
                
                # Check for all -inf
                if (task_logits <= mask_value * 0.99).all():
                     print("WARNING: All Task Logits -inf in select_action. Force picking 0.")
                     task_action = torch.tensor(0).to(self.device)
                     task_logprob = torch.tensor(0.0).to(self.device)
                else:
                    if temperature != 1.0:
                        task_logits = task_logits / max(temperature, 1e-5)
                    task_dist = Categorical(logits=task_logits.float())
                    task_action = task_dist.sample()
                    task_logprob = task_dist.log_prob(task_action)
            
            t_idx = task_action.item()
            selected_task_emb = x_dict['task'][t_idx].unsqueeze(0) # [1, H]
            
            # 获取任务的人数需求
            raw_demand = obs['task'].x[t_idx, -1].item()
            demand = int(raw_demand)
            if demand < 1: demand = 1 # Safety clamp
            
            # ------------------
            # 2. 选择站位 (Select Station)
            # ------------------
            specific_station_mask = None
            if mask_station_matrix is not None:
                # [N, S] -> [1, S]
                specific_station_mask = mask_station_matrix[t_idx].unsqueeze(0)
            
            with self.autocast_context():
                station_embs = x_dict['station'].unsqueeze(0)
                station_logits = active_policy.station_head(selected_task_emb, station_embs, mask=specific_station_mask if not no_mask else None)
            
            if torch.isnan(station_logits).any():
                station_logits = torch.nan_to_num(station_logits, nan=mask_value)
            
            if deterministic:
                if specific_station_mask is not None and not no_mask:
                     station_logits = station_logits.masked_fill(specific_station_mask, mask_value)
                station_action = torch.argmax(station_logits)
                station_logprob = torch.tensor(0.0).to(self.device)
            else:
                if specific_station_mask is not None and not no_mask:
                     station_logits = station_logits.masked_fill(specific_station_mask, mask_value)
                
                if (station_logits <= mask_value * 0.99).all():
                     print("WARNING: All Station Logits -inf. Force picking 0.")
                     station_action = torch.tensor(0).to(self.device)
                     station_logprob = torch.tensor(0.0).to(self.device)
                else:
                    if temperature != 1.0:
                        station_logits = station_logits / max(temperature, 1e-5)
                    station_dist = Categorical(logits=station_logits.float())
                    station_action = station_dist.sample()
                    station_logprob = station_dist.log_prob(station_action)
                
            # ------------------
            # 3. 选择工人 (Select Workers) - 自回归
            # ------------------
            team_indices = []
            worker_logprobs = []
            
            # 动态 Mask: 初始 Mask + 技能 Mask
            current_worker_mask = mask_worker.clone() if mask_worker is not None else torch.zeros(obs['worker'].num_nodes, dtype=torch.bool).to(self.device)
            
            worker_feats = obs['worker'].x
            worker_skills = worker_feats[:, 1:11] # 10 dim
            
            task_type_idx = torch.argmax(obs['task'].x[t_idx, 5:15]).item() 
            
            has_skill = worker_skills[:, task_type_idx] > 0.5
            skill_mask = ~has_skill 
            
            s_act = station_action.item() + 1
            worker_locks = torch.argmax(worker_feats[:, 13:21], dim=1)
            lock_mask = (worker_locks != 0) & (worker_locks != s_act)
            
            if no_mask:
                current_worker_mask = skill_mask.to(self.device)
            else:
                current_worker_mask = current_worker_mask | skill_mask.to(self.device) | lock_mask.to(self.device)

            worker_embs = x_dict['worker'].unsqueeze(0)
            
            # 加入迭代阈值和 Fallback 防止因掩码过度重叠发生死循环
            max_iter = demand * 2
            iter_cnt = 0
            
            # 初始化团队记忆
            current_team_emb = None 
            
            while len(team_indices) < demand and iter_cnt < max_iter:
                iter_cnt += 1
                
                # 还有可选工人吗?
                if current_worker_mask.all():
                    break
                
                with self.autocast_context():
                    worker_logits = active_policy.worker_head.forward_choice(selected_task_emb, worker_embs, mask=current_worker_mask, current_team_emb=current_team_emb)
                
                if torch.isnan(worker_logits).any():
                    worker_logits = torch.nan_to_num(worker_logits, nan=mask_value)
                
                if deterministic:
                     if not no_mask: worker_logits = worker_logits.masked_fill(current_worker_mask, mask_value)
                     if (worker_logits <= mask_value * 0.99).all(): break
                     
                     w_action = torch.argmax(worker_logits)
                     w_lp = torch.tensor(0.0).to(self.device)
                else:
                     if not no_mask: worker_logits = worker_logits.masked_fill(current_worker_mask, mask_value)
                     
                     if (worker_logits <= mask_value * 0.99).all():
                         break # 无法继续选人
                     
                     if temperature != 1.0:
                         worker_logits = worker_logits / max(temperature, 1e-5)
                         
                     w_dist = Categorical(logits=worker_logits)
                     w_action = w_dist.sample()
                     w_lp = w_dist.log_prob(w_action)
                
                w_idx = w_action.item()
                team_indices.append(w_idx)
                worker_logprobs.append(w_lp)
                
                # 刷新已选团队表征记忆
                selected_worker_feats = worker_embs[0, team_indices, :]
                current_team_emb = selected_worker_feats.mean(dim=0, keepdim=True) # [1, H]
                
                # 更新 Mask (选过的人不能再选)
                current_worker_mask = current_worker_mask.clone() # 确保不 原地修改 影响下一轮
                current_worker_mask[w_idx] = True
            
            # [兜底逻辑] 若因过度竞争或死锁选不够人选
            if len(team_indices) < demand:
                if is_eval:
                    # [Evaluation Strict Mode] 验证期间绝对不允许兜底作弊！
                    # 如果选不够人，说明策略出现断层死锁，直接将失败上传以施加真实的验证集惩罚。
                    return None, 0.0, 0.0, None, True
                    
                # [Zero-Fallback Enforcement] 原有的兜底机制已被彻底移除。
                # 由于环境的 get_masks() 已经在物理和拓扑层面上保证了只有当满足 demand 人数（且技能、工位锁定状态都符合要求）时，
                # 站位和任务才是合法的。如果在这里选不出足够的人，说明前置掩码与内层选人掩码存在逻辑脱节，或出现了未知的计算漏洞。
                # 此时绝不可再凑数塞入假人或存入假概率，这会导致后期 update 产生爆炸的虚假 KL 并诱发一连串的崩溃！
                raise RuntimeError(
                    f"FATAL DEADLOCK: Failed to select enough valid workers (needed {demand}, got {len(team_indices)}).\n"
                    f"The masking logic in environment get_masks() strictly guarantees worker sufficiency.\n"
                    f"No manual fallback is ever allowed to preserve the KL purity. Please inspect the mask consistency!"
                )
            
            
            total_worker_logprob = sum(worker_logprobs) if worker_logprobs else torch.tensor(0.0).to(self.device)
            
            action_logprob = task_logprob + station_logprob + total_worker_logprob
            # 物理隔离 Critic 防止其巨大的 Value Error 梯度捣毁底层共享 GAT 拓扑特征
            # 传入完整的 state (batch_data)，由于处于 with torch.no_grad() 下，此处无需 detach，直接前向提取价值。
            with self.autocast_context():
                state_value = active_policy.get_value(obs, actor_x_dict_encoded=x_dict)
            
            action_tuple = (t_idx, station_action.item(), team_indices)
            
            # 检查 action 对于 soft penalty 的有效性
            is_invalid_action = False
            if mask_task is not None and mask_task[t_idx].item():
                is_invalid_action = True
            if specific_station_mask is not None and specific_station_mask[0, station_action.item()].item():
                is_invalid_action = True
            if mask_worker is not None:
                for w_idx in team_indices:
                    if mask_worker[w_idx].item():
                        is_invalid_action = True
            
        return action_tuple, action_logprob.item(), state_value.item(), specific_station_mask, is_invalid_action

    def select_actions_batch(
        self,
        obs_list: List[HeteroData],
        mask_task_list: List[Optional[torch.Tensor]],
        mask_station_matrix_list: List[Optional[torch.Tensor]],
        mask_worker_list: List[Optional[torch.Tensor]],
        deterministic: bool = False,
        temperature: float = 1.0,
        is_eval: bool = False
    ) -> List[Tuple[Tuple[int, int, List[int]], float, float, Optional[torch.Tensor], bool]]:
        """
        批量选择动作 (Batch Select Action)。
        
        Args:
            obs_list: 异构图观测数据列表 (List[HeteroData])
            mask_task_list: 每个环境对应的 [N] Bool Tensor, True=Invalid
            mask_station_matrix_list: 每个环境对应的 [N, S] Bool Tensor, True=Invalid
            mask_worker_list: 每个环境对应的 [W] Bool Tensor, True=Invalid (Global)
            deterministic: 是否确定性选择
            temperature: 采样温度
            is_eval: 是否是评估模式
            
        Returns:
            results: List of Tuples containing (action_tuple, action_logprob, state_value, specific_station_mask, is_invalid_action)
        """
        no_mask = configs.ablation_no_mask
        mask_value = -1e4
        
        if self.use_schedule_free:
            if is_eval:
                self.optimizer.eval()
            else:
                self.optimizer.train()
        
        # 决定当前激活的大脑 (Eval+EMA 时使用影子网络)
        if is_eval and getattr(self, 'use_ema', False) and hasattr(self, 'ema_policy'):
            active_policy = self.ema_policy
        else:
            active_policy = self.policy

        batch_size = len(obs_list)
        results = []

        with torch.no_grad():
            # 1. 批量打包异构图观测数据并送入 GPU，以 O(1) 复杂度运行 GNN 编码和 Critic 价值网络
            batch_obs = Batch.from_data_list(obs_list).to(self.device)
            
            with self.autocast_context():
                x_dict_batch, global_context_batch = active_policy(batch_obs)
                state_values_batch = active_policy.get_value(batch_obs, actor_x_dict_encoded=x_dict_batch)

            # 2. 逐个提取各环境的局部子图特征，在主进程执行轻量的 Pointer Head 自回归动作选择
            for i in range(batch_size):
                # 依靠 PyG 的 .batch 索引对子图特征进行局部切分
                task_mask = (batch_obs['task'].batch == i)
                station_mask = (batch_obs['station'].batch == i)
                worker_mask = (batch_obs['worker'].batch == i)

                task_embs = x_dict_batch['task'][task_mask]
                station_embs = x_dict_batch['station'][station_mask]
                worker_embs = x_dict_batch['worker'][worker_mask]
                
                global_context_i = global_context_batch[i].unsqueeze(0)
                
                # ------------------
                # 2.1 选择工序 (Select Task)
                # ------------------
                m_task = mask_task_list[i].to(self.device) if mask_task_list[i] is not None else None
                with self.autocast_context():
                    task_logits = active_policy.task_head(task_embs, global_context_i, mask=m_task if not no_mask else None)
                
                if torch.isnan(task_logits).any():
                    task_logits = torch.nan_to_num(task_logits, nan=mask_value)
                
                if deterministic:
                    if m_task is not None and not no_mask:
                        task_logits = task_logits.masked_fill(m_task, mask_value)
                    task_action = torch.argmax(task_logits)
                    task_logprob = torch.tensor(0.0).to(self.device)
                else:
                    if m_task is not None and not no_mask:
                         task_logits = task_logits.masked_fill(m_task, mask_value)
                    
                    if (task_logits <= mask_value * 0.99).all():
                         print(f"WARNING: All Task Logits -inf in select_actions_batch for env {i}. Force picking 0.")
                         task_action = torch.tensor(0).to(self.device)
                         task_logprob = torch.tensor(0.0).to(self.device)
                    else:
                        if temperature != 1.0:
                            task_logits = task_logits / max(temperature, 1e-5)
                        task_dist = Categorical(logits=task_logits.float())
                        task_action = task_dist.sample()
                        task_logprob = task_dist.log_prob(task_action)
                
                t_idx = task_action.item()
                selected_task_emb = task_embs[t_idx].unsqueeze(0) # [1, H]
                
                # 获取该任务的工人人数需求
                raw_demand = obs_list[i]['task'].x[t_idx, -1].item()
                demand = int(raw_demand)
                if demand < 1: demand = 1
                
                # ------------------
                # 2.2 选择站位 (Select Station)
                # ------------------
                m_station = mask_station_matrix_list[i]
                specific_station_mask = None
                if m_station is not None:
                    specific_station_mask = m_station[t_idx].unsqueeze(0).to(self.device)
                
                with self.autocast_context():
                    station_embs_i = station_embs.unsqueeze(0) # [1, S, H]
                    station_logits = active_policy.station_head(selected_task_emb, station_embs_i, mask=specific_station_mask if not no_mask else None)
                
                if torch.isnan(station_logits).any():
                    station_logits = torch.nan_to_num(station_logits, nan=mask_value)
                
                if deterministic:
                    if specific_station_mask is not None and not no_mask:
                         station_logits = station_logits.masked_fill(specific_station_mask, mask_value)
                    station_action = torch.argmax(station_logits)
                    station_logprob = torch.tensor(0.0).to(self.device)
                else:
                    if specific_station_mask is not None and not no_mask:
                         station_logits = station_logits.masked_fill(specific_station_mask, mask_value)
                    
                    if (station_logits <= mask_value * 0.99).all():
                         print(f"WARNING: All Station Logits -inf in select_actions_batch for env {i}. Force picking 0.")
                         station_action = torch.tensor(0).to(self.device)
                         station_logprob = torch.tensor(0.0).to(self.device)
                    else:
                        if temperature != 1.0:
                            station_logits = station_logits / max(temperature, 1e-5)
                        station_dist = Categorical(logits=station_logits.float())
                        station_action = station_dist.sample()
                        station_logprob = station_dist.log_prob(station_action)
                
                # ------------------
                # 2.3 选择工人 (Select Workers) - 自回归
                # ------------------
                team_indices = []
                worker_logprobs = []
                
                m_worker = mask_worker_list[i]
                obs_worker_num_nodes = obs_list[i]['worker'].num_nodes
                current_worker_mask = m_worker.clone().to(self.device) if m_worker is not None else torch.zeros(obs_worker_num_nodes, dtype=torch.bool).to(self.device)
                
                worker_feats = obs_list[i]['worker'].x
                worker_skills = worker_feats[:, 1:11]
                
                task_type_idx = torch.argmax(obs_list[i]['task'].x[t_idx, 5:15]).item() 
                has_skill = worker_skills[:, task_type_idx] > 0.5
                skill_mask = ~has_skill 
                
                s_act = station_action.item() + 1
                worker_locks = torch.argmax(worker_feats[:, 13:21], dim=1)
                lock_mask = (worker_locks != 0) & (worker_locks != s_act)
                
                if no_mask:
                    current_worker_mask = skill_mask.to(self.device)
                else:
                    current_worker_mask = current_worker_mask | skill_mask.to(self.device) | lock_mask.to(self.device)
    
                worker_embs_i = worker_embs.unsqueeze(0) # [1, W, H]
                
                max_iter = demand * 2
                iter_cnt = 0
                current_team_emb = None 
                
                while len(team_indices) < demand and iter_cnt < max_iter:
                    iter_cnt += 1
                    
                    if current_worker_mask.all():
                        break
                    
                    with self.autocast_context():
                        worker_logits = active_policy.worker_head.forward_choice(selected_task_emb, worker_embs_i, mask=current_worker_mask, current_team_emb=current_team_emb)
                    
                    if torch.isnan(worker_logits).any():
                        worker_logits = torch.nan_to_num(worker_logits, nan=mask_value)
                    
                    if deterministic:
                         if not no_mask: worker_logits = worker_logits.masked_fill(current_worker_mask, mask_value)
                         if (worker_logits <= mask_value * 0.99).all(): break
                         
                         w_action = torch.argmax(worker_logits)
                         w_lp = torch.tensor(0.0).to(self.device)
                    else:
                         if not no_mask: worker_logits = worker_logits.masked_fill(current_worker_mask, mask_value)
                         if (worker_logits <= mask_value * 0.99).all():
                             break
                         
                         if temperature != 1.0:
                             worker_logits = worker_logits / max(temperature, 1e-5)
                             
                         w_dist = Categorical(logits=worker_logits)
                         w_action = w_dist.sample()
                         w_lp = w_dist.log_prob(w_action)
                    
                    w_idx = w_action.item()
                    team_indices.append(w_idx)
                    worker_logprobs.append(w_lp)
                    
                    selected_worker_feats = worker_embs_i[0, team_indices, :]
                    current_team_emb = selected_worker_feats.mean(dim=0, keepdim=True)
                    
                    current_worker_mask = current_worker_mask.clone()
                    current_worker_mask[w_idx] = True
                
                # 若因过度竞争或死锁选不够工人
                if len(team_indices) < demand:
                    if is_eval:
                        # 评估严格模式：直接记录失败状态
                        results.append((None, 0.0, 0.0, None, True))
                        continue
                    raise RuntimeError(
                        f"FATAL DEADLOCK: Failed to select enough valid workers (needed {demand}, got {len(team_indices)}).\n"
                        f"Please inspect the mask consistency!"
                    )
                
                total_worker_logprob = sum(worker_logprobs) if worker_logprobs else torch.tensor(0.0).to(self.device)
                action_logprob = task_logprob + station_logprob + total_worker_logprob
                state_value = state_values_batch[i].item()
                action_tuple = (t_idx, station_action.item(), team_indices)
                
                # 检查 action 是否为无效动作
                is_invalid_action = False
                if m_task is not None and m_task[t_idx].item():
                    is_invalid_action = True
                if specific_station_mask is not None and specific_station_mask[0, station_action.item()].item():
                    is_invalid_action = True
                if m_worker is not None:
                    for w_idx in team_indices:
                        if m_worker[w_idx].item():
                            is_invalid_action = True
                
                results.append((action_tuple, action_logprob.item(), state_value, specific_station_mask, is_invalid_action))
                
        return results

    def update(self, memory: Any, env: Any = None, current_ep: int = 1) -> Dict[str, float]:
        """
        PPO 更新逻辑。
        
        Args:
            memory: 存储轨迹的 Buffer
            
        Returns:
            metrics: dict, 用于 TensorBoard 记录
        """
        # 1. 计算广义优势估计 (GAE - Generalized Advantage Estimation)
        # 将 rewards 与 values 张量化以进行 GAE 计算
        mem_rewards = memory.rewards
        mem_is_terminals = memory.is_terminals
        mem_is_truncated = getattr(memory, 'is_truncated', [False] * len(mem_rewards))
        
        # 提取存储在 states 中的 state_values
        # (这需要在 select_action 之后被记录下来，如果没有记录，回退为普通的 MC 回报加基线)
        if hasattr(memory, 'values') and len(memory.values) == len(mem_rewards):
            advantages, rewards = self.compute_gae_returns(
                rewards=mem_rewards,
                terminals=mem_is_terminals,
                values=memory.values,
                gamma=self.gamma,
                gae_lambda=self.gae_lambda,
                truncated=mem_is_truncated,
            )
        else:
            # Fallback 到 Monte-Carlo + Advantage (如果缺少 Value 记录)
            rewards = []
            discounted_reward = 0
            for reward, is_terminal, is_trunc in zip(reversed(mem_rewards), reversed(mem_is_terminals), reversed(mem_is_truncated)):
                if is_terminal or is_trunc:
                    discounted_reward = 0
                discounted_reward = reward + (self.gamma * discounted_reward)
                rewards.insert(0, discounted_reward)
                
            rewards = torch.tensor(rewards, dtype=torch.float32)
            # 兼容处理
            advantages = rewards.clone()
            
        # 归一化 Advantages 与 Returns (有助于长期负反馈环境的训练稳定性)
        if advantages.std() > 1e-7:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-7)
        else:
            advantages = advantages - advantages.mean()
            
        # [CRITICAL FIX: Removed Return Normalization]
        # 绝不应对 Critic 的 Target Returns 进行动态批次标准化，
        # 否则每一轮 Update 的均值和方差都在变（移动靶），导致 Critic 永远无法收敛，产生巨大的梯度震荡。
        # 我们改用配置中的静态系数缩小全局 reward。
        
        # 2. 准备 Batch 数据
        old_actions = memory.actions 
        old_logprobs = torch.tensor(memory.logprobs, dtype=torch.float32)
        
        # Pad Team List (变长 -> 定长 Tensor)
        max_team_size = max(len(a[2]) for a in old_actions) if old_actions else 1
        
        b_task = torch.tensor([a[0] for a in old_actions], dtype=torch.long)
        b_station = torch.tensor([a[1] for a in old_actions], dtype=torch.long)
        
        team_list = []
        for a in old_actions:
            t = a[2]
            pad = [-1] * (max_team_size - len(t))
            team_list.append(t + pad)
        b_team = torch.tensor(team_list, dtype=torch.long)
        
        # Attach targets to Data objects for Batching
        enable_gpu_batch = getattr(configs, 'enable_gpu_batch_rebuild', False) and env is not None
        N_samples = len(memory.states)
        
        if not enable_gpu_batch:
            rebuilt_states = []
            if env is not None:
                for snap in memory.states:
                    rebuilt_states.append(env.rebuild_state_from_snapshot(snap))
            else:
                rebuilt_states = memory.states
                
            for i, state in enumerate(rebuilt_states):
                state.y_task = b_task[i].unsqueeze(0)
                state.y_station = b_station[i].unsqueeze(0)
                state.y_team = b_team[i].unsqueeze(0) 
                state.y_logprob = old_logprobs[i].unsqueeze(0)
                state.y_reward = rewards[i].unsqueeze(0)
                state.y_advantage = advantages[i].unsqueeze(0)
                
                # [Added] Load original state values for PPO Value Clipping
                if len(memory.values) > i:
                    state.y_value = torch.tensor([memory.values[i]], dtype=torch.float32)
                
                if i < len(memory.masks):
                    t_mask, s_mask, w_mask = memory.masks[i]
                    state.y_task_mask = t_mask
                    state.y_station_mask = s_mask
                    state.y_worker_mask = w_mask
            
            import os
            num_workers = 0 if os.name == 'nt' else 4
            loader = DataLoader(rebuilt_states, batch_size=self.batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
            num_batches = len(loader)
            print(f"PPO Update: BatchSize={self.batch_size}, Total Batches={num_batches} (CPU DataLoader)")
        else:
            num_batches = (N_samples + self.batch_size - 1) // self.batch_size
            print(f"PPO Update: BatchSize={self.batch_size}, Total Batches={num_batches} (GPU In-place Rebuild)")
        
        # 3. PPO Optimization Loop
        avg_loss = 0
        avg_policy_loss = 0
        avg_value_loss = 0
        avg_entropy_loss = 0
        avg_task_entropy = 0
        avg_station_entropy = 0
        avg_team_entropy = 0
        update_counts = 0
        approx_kls = []
        explained_vars = []
        
        # 收集 batch 级 Critic 预测偏差与优势分布
        batch_pred_vals = []
        batch_target_rets = []
        batch_abs_errors = []
        batch_adv_means = []
        batch_adv_stds = []
        
        if self.use_schedule_free:
             self.optimizer.train()
        
        self.optimizer.zero_grad()
            
        final_epoch = self.k_epochs - 1
        kl_meltdown_occurred = False 
        total_batches_diagnosed = 0 
        kl_exceeded_count = 0
        for i_epoch in range(self.k_epochs):
            epoch_kls = []
            
            if enable_gpu_batch:
                shuffled_indices = np.random.permutation(N_samples)
                step_items = range(num_batches)
            else:
                step_items = loader
                
            for step_idx, item in enumerate(step_items):
                if enable_gpu_batch:
                    start_idx = item * self.batch_size
                    end_idx = min(start_idx + self.batch_size, N_samples)
                    batch_idx = shuffled_indices[start_idx:end_idx]
                    snapshots_batch = [memory.states[idx] for idx in batch_idx]
                    
                    dataset_ids = [snap.get('dataset_idx', 0) for snap in snapshots_batch]
                    worker_lens = [len(snap['worker_free_time']) for snap in snapshots_batch]
                    if len(set(dataset_ids)) > 1 or len(set(worker_lens)) > 1:
                        # 兜底退回
                        batch_data_list = []
                        for idx in batch_idx:
                            snap = memory.states[idx]
                            state = env.rebuild_state_from_snapshot(snap)
                            state.y_task = b_task[idx].unsqueeze(0)
                            state.y_station = b_station[idx].unsqueeze(0)
                            state.y_team = b_team[idx].unsqueeze(0)
                            state.y_logprob = old_logprobs[idx].unsqueeze(0)
                            state.y_reward = rewards[idx].unsqueeze(0)
                            state.y_advantage = advantages[idx].unsqueeze(0)
                            if len(memory.values) > idx:
                                state.y_value = torch.tensor([memory.values[idx]], dtype=torch.float32)
                            if idx < len(memory.masks):
                                t_mask, s_mask, w_mask = memory.masks[idx]
                                state.y_task_mask = t_mask
                                state.y_station_mask = s_mask
                                state.y_worker_mask = w_mask
                            batch_data_list.append(state)
                        batch = Batch.from_data_list(batch_data_list).to(self.device)
                    else:
                        # GPU 原地覆写
                        batch = self.gpu_graph_manager.batched_rebuild_on_gpu(snapshots_batch, env)
                        
                        # 直接在 GPU 上进行 Tensor 绑定
                        batch.y_task = b_task[batch_idx].to(self.device)
                        batch.y_station = b_station[batch_idx].to(self.device)
                        batch.y_team = b_team[batch_idx].to(self.device)
                        batch.y_logprob = old_logprobs[batch_idx].to(self.device)
                        batch.y_reward = rewards[batch_idx].to(self.device)
                        batch.y_advantage = advantages[batch_idx].to(self.device)
                        
                        if len(memory.values) > 0:
                            b_vals = [memory.values[idx] for idx in batch_idx]
                            batch.y_value = torch.tensor(b_vals, dtype=torch.float32, device=self.device)
                            
                        b_masks = [memory.masks[idx] for idx in batch_idx]
                        batch.y_task_mask = torch.cat([m[0] for m in b_masks], dim=0).to(self.device)
                        batch.y_station_mask = torch.cat([m[1] for m in b_masks], dim=0).to(self.device)
                        batch.y_worker_mask = torch.cat([m[2] for m in b_masks], dim=0).to(self.device)
                else:
                    batch = item.to(self.device)
                    # 领域随机化后 HeteroData 的 worker 数可能不同，
                    # PyG DataLoader 产出裸 HeteroData 时缺少 .batch 属性，
                    # 此时强制包装为 Batch 以确保 to_dense_batch 可用
                    if not hasattr(batch['task'], 'batch'):
                        batch = Batch.from_data_list([batch]).to(self.device)
                
                with self.autocast_context():
                    # 当前策略的前向传播
                    x_dict, global_context = self.policy(batch)
                    
                    # 独立骨干评估 state_values
                    state_values = self.policy.get_value(batch, actor_x_dict_encoded=x_dict).view(-1)
                    
                    # --- Re-evaluate LogProbs ---
                    # A. Task LogProb
                    from torch_geometric.utils import to_dense_batch
                    task_x, p_mask = to_dense_batch(x_dict['task'], batch['task'].batch)
                    
                    # 恢复 Mask
                    if hasattr(batch, 'y_task_mask'):
                        logical_task_mask, _ = to_dense_batch(batch.y_task_mask, batch['task'].batch)
                        combined_task_mask = logical_task_mask | (~p_mask)
                    else:
                        combined_task_mask = ~p_mask
                        
                    task_logits = self.policy.task_head(task_x, global_context, mask=combined_task_mask)
                    if torch.isnan(task_logits).any(): task_logits = torch.nan_to_num(task_logits, nan=(torch.finfo(task_logits.dtype).min / 2.0))
                    
                    task_dist = Categorical(logits=task_logits.float())
                    task_lp = task_dist.log_prob(batch.y_task)
                    task_entropy = task_dist.entropy()
                    
                    # B. Station LogProb
                    batch_indices = torch.arange(batch.y_task.size(0)).to(self.device)
                    sel_task_emb = task_x[batch_indices, batch.y_task] 
                    
                    station_x, s_p_mask = to_dense_batch(x_dict['station'], batch['station'].batch)
                    
                    if hasattr(batch, 'y_station_mask'):
                        dense_s_mask, _ = to_dense_batch(batch.y_station_mask, batch['task'].batch)
                        specific_station_mask = dense_s_mask[batch_indices, batch.y_task]
                        curr_s_mask = specific_station_mask | (~s_p_mask)
                    else:
                        curr_s_mask = ~s_p_mask
                    
                    station_logits = self.policy.station_head(sel_task_emb, station_x, mask=curr_s_mask)
                    if torch.isnan(station_logits).any(): station_logits = torch.nan_to_num(station_logits, nan=(torch.finfo(station_logits.dtype).min / 2.0))
                    
                    station_dist = Categorical(logits=station_logits.float())
                    station_lp = station_dist.log_prob(batch.y_station)
                    station_entropy = station_dist.entropy()
                    
                    # C. Worker Team LogProb
                    worker_x, w_p_mask = to_dense_batch(x_dict['worker'], batch['worker'].batch)
                    team_lp = torch.zeros_like(task_lp)
                    team_entropy = torch.zeros_like(task_entropy)
                    
                    if hasattr(batch, 'y_worker_mask') and not getattr(configs, 'ablation_no_mask', False):
                         d_w_mask, _ = to_dense_batch(batch.y_worker_mask.float(), batch['worker'].batch)
                         curr_mask = (d_w_mask > 0.5) | (~w_p_mask)
                    else:
                         curr_mask = (~w_p_mask)
                    
                    # Add Skill Mask based on the selected task
                    task_raw, _ = to_dense_batch(batch['task'].x, batch['task'].batch)
                    sel_task_raw = task_raw[batch_indices, batch.y_task]
                    task_type_idx = torch.argmax(sel_task_raw[:, 5:15], dim=1) # [B]
                    
                    worker_raw, _ = to_dense_batch(batch['worker'].x, batch['worker'].batch)
                    worker_skills = worker_raw[:, :, 1:11] # [B, Max_W, 10]
                    
                    B_size, Max_W_size = worker_skills.shape[0], worker_skills.shape[1]
                    b_indices_expanded = torch.arange(B_size).view(-1, 1).expand(-1, Max_W_size).reshape(-1)
                    w_indices_expanded = torch.arange(Max_W_size).view(1, -1).expand(B_size, -1).reshape(-1)
                    t_indices_expanded = task_type_idx.view(-1, 1).expand(-1, Max_W_size).reshape(-1)
                    
                    has_skill_flat = worker_skills[b_indices_expanded, w_indices_expanded, t_indices_expanded] > 0.5
                    skill_mask = (~has_skill_flat).view(B_size, Max_W_size).to(self.device)
                    
                    s_act = batch.y_station + 1 # [B]
                    worker_locks = torch.argmax(worker_raw[:, :, 13:21], dim=2) # [B, Max_W]
                    s_act_expanded = s_act.view(B_size, 1).expand(B_size, Max_W_size).to(self.device)
                    lock_mask = (worker_locks != 0) & (worker_locks != s_act_expanded)
                    
                    curr_mask = curr_mask | skill_mask | lock_mask.to(self.device)
                    
                    current_team_emb = None # [B, H]
                    team_emb_sum = torch.zeros(B_size, worker_x.size(-1)).to(self.device)
                    team_cnt = torch.zeros(B_size, 1).to(self.device)
                    
                    for k in range(batch.y_team.size(1)):
                        target = batch.y_team[:, k] 
                        valid_step = (target != -1)
                        if not valid_step.any(): continue
                        
                        logits = self.policy.worker_head.forward_choice(sel_task_emb, worker_x, mask=curr_mask, current_team_emb=current_team_emb)
                        if torch.isnan(logits).any(): logits = torch.nan_to_num(logits, nan=(torch.finfo(logits.dtype).min / 2.0))
                        
                        dist = Categorical(logits=logits.float())
                        step_lp = dist.log_prob(torch.clamp(target, min=0)) 
                        team_lp[valid_step] += step_lp[valid_step]
                        team_entropy[valid_step] += dist.entropy()[valid_step]
                        
                        # Update current_team_emb
                        valid_b_indices = torch.nonzero(valid_step).squeeze(-1)
                        valid_targets = target[valid_step]
                        
                        selected_feats = worker_x[valid_b_indices, valid_targets]
                        
                        # 使用 clone() 保障 PyTorch 自动求导机制的连续性 (Gradient Preservation)
                        next_team_emb_sum = team_emb_sum.clone()
                        next_team_cnt = team_cnt.clone()
                        
                        next_team_emb_sum[valid_b_indices] += selected_feats
                        next_team_cnt[valid_b_indices] += 1
                        
                        team_emb_sum = next_team_emb_sum
                        team_cnt = next_team_cnt
                        
                        current_team_emb = team_emb_sum / torch.clamp(team_cnt, min=1.0)
                        
                        # Update mask for next worker in team
                        curr_mask = curr_mask.clone()
                        curr_mask[valid_b_indices, target[valid_step]] = True
                                
                    total_lp = task_lp + station_lp + team_lp
                    entropy = task_entropy + station_entropy + team_entropy
                    old_lp = batch.y_logprob.view(-1)
                    log_ratio, safe_log_ratio, ratios = self.compute_stable_log_ratio_and_ratio(total_lp, old_lp)
                    
                    # --- PPO Loss Calculation ---
                    with torch.no_grad():
                        approx_kl = ((ratios - 1) - safe_log_ratio).mean()
                        epoch_kls.append(approx_kl.item())
    
                    # 极简 KL 熔断机制 (Meltdown Protection)
                    loss_scale = 1.0
                    hard_limit = self.kl_early_stop
                    
                    if approx_kl.item() > hard_limit:
                        kl_exceeded_count += 1
                        loss_scale = 0.01
    
                    # Use GAE advantages if available, else batch.y_reward - state_values (MC fallback)
                    b_reward = batch.y_reward.view(-1)
                    b_adv = batch.y_advantage.view(-1) if hasattr(batch, 'y_advantage') else (b_reward - state_values.detach())
                    
                    # Calculate Explained Variance
                    var_y = torch.var(b_reward)
                    exp_var = 1.0 - torch.var(b_reward - state_values.detach()) / (var_y + 1e-8)
                    explained_vars.append(exp_var.item())
                    
                    # 动态衰减探索上限
                    progress = min(1.0, self.current_step / max(1, self.total_timesteps))
                    curr_eps_clip = self.eps_clip - progress * (self.eps_clip - 0.05)
                    
                    surr1 = ratios * b_adv
                    surr2 = torch.clamp(ratios, 1-curr_eps_clip, 1+curr_eps_clip) * b_adv
                    
                    policy_loss = -torch.min(surr1, surr2).mean()
                    
                    c_val = configs.c_value
                    decay_eps = max(1, configs.entropy_decay_episodes)
                    
                    ent_progress = min(1.0, current_ep / decay_eps)
                    
                    c_ent_base = configs.c_entropy
                    c_ent_end = configs.c_entropy_end
                    import math
                    c_ent = c_ent_end + (c_ent_base - c_ent_end) * math.exp(-3.0 * ent_progress)
                    
                    c_pol = configs.c_policy
                    
                    old_values = batch.y_value.view(-1) if hasattr(batch, 'y_value') else None
                    value_loss_raw = self.compute_value_loss(
                        state_values=state_values,
                        returns=b_reward,
                        old_values=old_values,
                        clip_range=curr_eps_clip,
                    )
                    value_loss = c_val * value_loss_raw
                    
                    # 动态获取当前 batch 中各决策分支的最大动作维度以进行熵归一化
                    max_task_dim = float(task_logits.size(-1))
                    max_station_dim = float(station_logits.size(-1))
                    max_worker_dim = float(worker_x.size(1))
                    
                    # 对各分支的熵分别在各自最大动作维度下采用对数尺度进行 [0, 1] 归一化
                    norm_task_entropy = task_entropy / math.log(max(2.0, max_task_dim))
                    norm_station_entropy = station_entropy / math.log(max(2.0, max_station_dim))
                    # 团队工人的最大熵以选择 2 个工人为基底算作 2.0 倍的最大工人维数对数
                    norm_team_entropy = team_entropy / (math.log(max(2.0, max_worker_dim)) * 2.0)
                    
                    # 设立分支解耦系数以独立控制和平衡各分支探索力度
                    c_ent_task = 1.0
                    c_ent_station = 1.5
                    c_ent_team = 0.5
                    
                    avg_normalized_entropy = (
                        c_ent_task * norm_task_entropy.mean() +
                        c_ent_station * norm_station_entropy.mean() +
                        c_ent_team * norm_team_entropy.mean()
                    )
                    entropy_loss = -c_ent * avg_normalized_entropy
                    
                    loss = c_pol * policy_loss + value_loss + entropy_loss
                    
                    # 应用软熔断缩放
                    loss = loss * loss_scale
                    
                    # Backprop
                    loss = loss / self.accumulation_steps # 归一化 Gradient
                
                # Scaled Backprop
                self.scaler.scale(loss).backward()
                
                if ((step_idx + 1) % self.accumulation_steps == 0) or (step_idx + 1 == num_batches):
                    self.scaler.unscale_(self.optimizer)
                    
                    # 独立参数梯度裁剪
                    actor_params = [p for n, p in self.policy.named_parameters() if 'critic' not in n and 'attn' not in n]
                    critic_params = [p for n, p in self.policy.named_parameters() if 'critic' in n or 'attn' in n]
                    
                    torch.nn.utils.clip_grad_norm_(actor_params, max_norm=0.5)
                    # 给 Critic 挂装远比 Actor 更薄弱的装甲，防止局部脉冲带崩全盘
                    torch.nn.utils.clip_grad_norm_(critic_params, max_norm=configs.clip_v_grad_norm)
                    
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                    
                    update_counts += 1
                
                # Log Stats (记录原始未缩放的 loss 用于诊断)
                avg_loss += (loss.item() / max(1e-8, loss_scale)) * self.accumulation_steps
                avg_policy_loss += policy_loss.item()
                avg_value_loss += value_loss_raw.item()
                avg_entropy_loss += entropy.mean().item()
                avg_task_entropy += task_entropy.mean().item()
                avg_station_entropy += station_entropy.mean().item()
                avg_team_entropy += team_entropy.mean().item()
                total_batches_diagnosed += 1
                
                # 记录 batch 级的预测偏差与优势分布，辅助细化 TensorBoard 诊断
                with torch.no_grad():
                    batch_pred_vals.append(state_values.mean().item())
                    batch_target_rets.append(b_reward.mean().item())
                    batch_abs_errors.append(torch.abs(state_values - b_reward).mean().item())
                    batch_adv_means.append(b_adv.mean().item())
                    batch_adv_stds.append(b_adv.std().item())
            
            # 尽早触发 early stopping，防止退化
            # 计算当前 epoch 的平均 KL
            curr_epoch_kl = sum(epoch_kls) / len(epoch_kls) if epoch_kls else 0.0
            
            # 我们始终记录最后一轮未掐断的 KL 作为自适应引擎的参考
            approx_kls = epoch_kls
            
            # 如果偏离超过硬阈值，提前终止本次 Update 循环以保护模型
            if curr_epoch_kl > self.kl_early_stop:
                print(f"      -> Early stopping at epoch {i_epoch+1} due to reaching max KL: {curr_epoch_kl:.4f}")
                break
                
        if kl_exceeded_count > 0:
            print(f"      [KL Warning] {kl_exceeded_count}/{total_batches_diagnosed} batches exceeded KL threshold {self.kl_early_stop}. (Extreme Braking Applied)")
            
        # (已移除冗杂的学习率下降逻辑，完全交给 Schedule-Free 或恒定 LR)
        mean_kl = sum(approx_kls) / len(approx_kls) if approx_kls else 0.0
        
        self.current_step += 1
        
        # [EMA 更新] 每一轮外部 Update 结束（包括内部 k_epochs）后，由主模型向影子模型进行一次 Exponential Moving Averaging 同步
        if getattr(self, 'use_ema', False) and hasattr(self, 'ema_policy'):
            alpha = self.ema_decay
            with torch.no_grad():
                for ema_param, param in zip(self.ema_policy.parameters(), self.policy.parameters()):
                    ema_param.data.copy_(alpha * ema_param.data + (1.0 - alpha) * param.data)
                
        mean_exp_var = sum(explained_vars) / len(explained_vars) if explained_vars else 0.0
        
        mean_pred_val = sum(batch_pred_vals) / len(batch_pred_vals) if batch_pred_vals else 0.0
        mean_target_ret = sum(batch_target_rets) / len(batch_target_rets) if batch_target_rets else 0.0
        mean_abs_err = sum(batch_abs_errors) / len(batch_abs_errors) if batch_abs_errors else 0.0
        mean_adv = sum(batch_adv_means) / len(batch_adv_means) if batch_adv_means else 0.0
        std_adv = sum(batch_adv_stds) / len(batch_adv_stds) if batch_adv_stds else 0.0
        memory_snapshot = self.get_memory_snapshot()
        self.clear_device_cache()
        
        metrics = {
            'Loss/Total': avg_loss / total_batches_diagnosed if total_batches_diagnosed > 0 else 0,
            'Loss/Policy': avg_policy_loss / total_batches_diagnosed if total_batches_diagnosed > 0 else 0,
            'Loss/Value': avg_value_loss / total_batches_diagnosed if total_batches_diagnosed > 0 else 0,
            'Loss/Entropy': avg_entropy_loss / total_batches_diagnosed if total_batches_diagnosed > 0 else 0,
            'Entropy/Task': avg_task_entropy / total_batches_diagnosed if total_batches_diagnosed > 0 else 0,
            'Entropy/Station': avg_station_entropy / total_batches_diagnosed if total_batches_diagnosed > 0 else 0,
            'Entropy/WorkerTeam': avg_team_entropy / total_batches_diagnosed if total_batches_diagnosed > 0 else 0,
            'Critic/Explained_Variance': mean_exp_var,
            'Critic/Value_Predictions_Mean': mean_pred_val,
            'Critic/Target_Returns_Mean': mean_target_ret,
            'Critic/Absolute_Error_Mean': mean_abs_err,
            'Critic/Advantage_Mean': mean_adv,
            'Critic/Advantage_Std': std_adv,
            'Policy/ApproxKL': mean_kl,
            'Policy/Meltdown_Count': kl_exceeded_count,
            'Train/LearningRate': self.optimizer.param_groups[0]['lr'],
            'Memory/Allocated_GB': memory_snapshot['allocated_gb'],
            'Memory/Reserved_GB': memory_snapshot['reserved_gb'],
        }
        return metrics


