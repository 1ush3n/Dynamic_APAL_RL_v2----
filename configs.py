
from dataclasses import dataclass, field
import os

@dataclass
class Config:
    # ------------------
    # 路径配置 (Paths)
    # ------------------
    data_dir: str = "data"
    data_file_path: str = os.path.join("data", "283.csv") # 默认验证集基准图
    worker_pool_path: str = os.path.join("data", "worker_pool_fixed.csv")
    
    # ------------------
    # 环境与图相关 (Environment & Graph)
    # ------------------
    n_m: int = 5                         # 站位数量 (Stations)
    n_w_max: int = 100                   # 工人池总上限 (最大可配置的工人数量，固定池容量)
    n_w_min: int = 60                    # 每回合训练随机抽取的最小工人数 (Domain Randomization)
    n_w: int = 80                        # 每回合训练抽取的最大工人数，及验证(Eval)阶段固定的工人数
    max_slots_per_station: int = 3       # 每站位同时执行的最大工序数（物理工位槽）
    
    # ------------------
    # 模型超参数 (Model Hyperparameters)
    # ------------------
    hidden_dim: int = 128                # 隐藏层维度 (Embedding Size)
    num_gat_layers: int = 5              # GAT 层数 (Message Passing Depth)
    num_heads: int = 4                   # 多头注意力头数 (Attention Heads)
    use_leaky_relu: bool = True          # [新增] 是否在深层网络和Critic中使用 LeakyReLU 以防止梯度消失/ReLU死亡
    use_layer_norm: bool = False          # [新增] 是否在特征嵌入和GAT中使用 LayerNorm (关闭可能有助于保留绝对尺度差异)
    
    task_feat_dim: int = 18              # Task Node Input Features (17 -> 18, 新增物料等待时间)
    worker_feat_dim: int = 22            # Worker Node Input Features (21 -> 22, 新增疲劳系数)
    station_feat_dim: int = 15           # Station Node Input Features
    
    # ------------------
    # 泛化性与域随机化 (Domain Randomization)
    # ------------------
    train_data_path_or_dir: str = "data/random_datasets"        # 290+715 混合训练目录
    switch_dataset_every_updates: int = 1                 # 频繁切换以增强泛化能力
    randomize_durations: bool = True                      # 开启随机工时扰动
    dur_random_range: float = 0.2                         # 扰动幅度
    curriculum_episodes: int = 0        # 训练前 N 轮强制关闭所有随机因子
    
    # ------------------
    # 动态事件 (Dynamic Events)
    # ------------------
    enable_dynamic_events: bool = True     # 是否在训练期间开启突发动态事件（域随机化的一部分）
    
    # ① 工人缺勤
    prob_worker_absent_base: float = 0.0   # 工人缺勤的基础概率（验证和推理时的默认值）
    prob_worker_absent_max: float = 0.15   # 训练时最大随机波动的缺勤概率
    absence_duration_min: float = 10.0      # 缺勤的最短时间 (小时)
    absence_duration_max: float = 50.0     # 缺勤的最长时间 (小时)
    
    # ② 工位故障与恢复
    enable_station_breakdown: bool = False  # 默认关闭以防干扰已有训练
    prob_station_breakdown_base: float = 0.0 # 每站故障基础概率 (eval时)
    prob_station_breakdown_max: float = 0.10 # 训练时每站最大概率
    breakdown_duration_min: float = 5.0     # 最短故障时间 (小时)
    breakdown_duration_max: float = 30.0    # 最长故障时间 (小时)
    breakdown_lost_slots_min: int = 1       # 最少损失槽位数
    breakdown_lost_slots_max: int = 5       # 最多损失槽位数

    # ③ 工时在线随机扰动
    enable_online_duration_perturb: bool = False # 默认关闭
    online_perturb_prob_per_step: float = 0.02   # 每步触发扰动的概率

    # ④ 物料延迟到达
    enable_material_delay: bool = False     # 默认关闭
    prob_material_delay_base: float = 0.0   # 物料延迟基础概率 (eval时)
    prob_material_delay_max: float = 0.10   # 训练时最大概率
    material_delay_min: float = 5.0         # 最短延迟 (小时)
    material_delay_max: float = 40.0        # 最长延迟 (小时)

    # ⑤ 工人疲劳衰减与恢复
    enable_worker_fatigue: bool = False     # 默认关闭
    fatigue_threshold_hours: float = 4.0    # 疲劳阈值 (连续工作N小时后效率开始衰减)
    fatigue_decay_slope: float = 0.05       # 每超阈值1小时效率下降比例
    fatigue_efficiency_floor: float = 0.60  # 效率下限
    fatigue_recovery_ratio: float = 0.5     # 空闲恢复折算率 (空闲1h ≈ 恢复0.5h疲劳)
    # ------------------
    # PPO 训练超参数 (PPO Training)
    # ------------------
    num_envs: int = 4                      # DPPO 并行环境数量
    lr: float = 5e-5                       # 初始学习率
    gamma: float = 0.999                   # 折扣因子
    k_epochs: int = 2                      # 每次更新循环次数
    eps_clip: float = 0.2                  # PPO Clip阈值
    clip_v_grad_norm: float = 0.05          # 保护 Value Network 梯度的防破甲护盾
    batch_size: int = 32                    # 严防爆显存
    r_coef_std: float = 0.5                # 解决坍缩效应
    
    estimated_cmax_station_slots: float = 3.0 
    
    c_policy: float = 1.0                  # Policy Loss 权重
    c_value: float = 0.5                   # Critic 价值损失权重
    
    r_coef_makespan: float = 1.0           # 宏观目标：Makespan 下班时间推移惩罚
    deadlock_penalty_multiplier: float = 1.5 # 死锁惩罚项 (相对于理想总完工时间的倍数)
    deadlock_penalty_constant: float = 50.0  # 恒定且温和的死锁罚分常数，不随图纸大小发生海啸式抖动
    reward_scale: float = 0.005            # 全局奖励缩放乘数
    
    use_dense_progress_reward: bool = False  # 是否启用密集进度引导奖励
    r_coef_progress: float = 2.0            # 密集进度奖励的系数
    enable_cpm_reward: bool = False          # 是否启用关键路径CPM重塑奖励
    enable_worker_queue_mask: bool = False   # 是否启用限制工人排队拥堵的动作掩码
    max_worker_queue_ratio: float = 10.0     # 允许工人最大排队时间比例（排队时间 / 平均任务工时）
    use_shared_trunk: bool = False           # 是否开启共享 Actor/Critic 图表征网络骨干
    use_gradient_checkpointing: bool = False  # 是否开启图注意力编码层梯度检查点
    enable_shadow_mask_verification: bool = False  # [Rollout加速] 训练默认关闭影子比对；测试中临时覆写为 True
    use_compile: bool = False                # 是否开启图编译加速 (torch.compile, 需 Linux+Triton)
    
    # ------------------
    # Rollout 前向采样加速 (Rollout Fast Path)
    # ------------------
    use_rollout_snapshot_fastpath: bool = True  # 是否启用轻量 snapshot + 主进程本地 rebuild 替代跨进程传输完整 HeteroData
    enable_rollout_profiler: bool = True        # 是否开启 Rollout 计时分析器
    rollout_profile_interval: int = 10           # 每 N 个 episode 记录一次性能指标到 TensorBoard
    rollout_profile_cuda_sync: bool = False      # Profiler 中是否强制 CUDA 同步计时（训练时关闭以免拖慢速度）
    
    c_entropy: float = 0.0001                
    c_entropy_end: float = 0.00001            
    entropy_decay_episodes: int = 100   
    accumulation_steps: int = 16       
    gae_lambda: float = 0.9               
    
    max_episodes: int = 300             
    update_every_episodes: int = 2       
    eval_freq: int = 2                  
    eval_temperature: float = 0.0         
    sample_temperature: float = 1.0        
    
    use_schedule_free: bool = True        # [核心开关] 开启 ScheduleFree 优化器防退化
    sf_warmup_steps: int = 30            # ScheduleFree 的预热步数 (建议为总更新次数的 5%-10%)
    use_ema: bool = False                 # 使用 ScheduleFree 时必须关闭传统的 EMA
    ema_decay: float = 0.995               
    
    enable_gpu_batch_rebuild: bool = True  # 是否启用 GPU 预分配 Batch 大图原地特征更新
    enable_gpu_tensor_masking: bool = True # 是否启用 GPU 张量化动作掩码并行计算
    
    kl_early_stop: float = 0.02            
    
    use_autoregressive_worker: bool = True  
    use_attention_critic: bool = True       
    
    ablation_no_mask: bool = False          
    ablation_no_gat: bool = False           
    ablation_no_pointer: bool = False       
    seed: int = 42                         
    
    # ------------------
    # 平台并行策略 (Platform Parallelism)
    # ------------------
    import platform
    num_envs_linux: int = 8                 # Linux 服务器默认并行环境数
    num_envs_windows: int = 2               # Windows 本机默认并行环境数（低显存）
    vector_env_start_method: str = "auto"   # 多进程启动方式: "auto" / "spawn" / "forkserver"

    # ------------------
    # 日志与监控 (Logging)
    # ------------------
    log_dir: str = "/root/tf-logs" if platform.system() == "Linux" else "tf-logs"
    
    # 报告生成 (Report Generation)
    generate_report_every_episodes: int = 100
    report_dir: str = "results/reports"
    
    def update_from_dict(self, kwargs: dict):
        """支持通过字典动态更新配置"""
        for k, v in kwargs.items():
            if hasattr(self, k):
                setattr(self, k, v)

# 全局单例实例化，保持向下兼容
configs = Config()

