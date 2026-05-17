import os
import time
import sys
import io
import traceback
import argparse

if sys.platform == 'win32':
    # 强制将标准输出重定向为 UTF-8，防止 Windows 终端在输出 Emoji 时崩溃
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    else:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)

import torch
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

# 添加项目根目录到路径
# (Removed hardcoded sys.path.append to comply with standard project struct)

from environment import AirLineEnv_Graph
from models.hb_gat_pn import HBGATPN
from ppo_agent import PPOAgent
from configs import configs
import pandas as pd
from baselines.heuristic.baseline_ga import GeneticAlgorithmScheduler
from utils.visualization import plot_gantt
import random
from utils.vector_env import VectorEnv

# 设置全局随机种子
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ---------------------------------------------------------------------------
# 经验回放缓冲区 (Memory Buffer)
# ---------------------------------------------------------------------------
class Memory:
    """
    存储 PPO 训练所需的轨迹数据。
    """
    def __init__(self):
        self.states = []
        self.actions = []
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []
        self.masks = [] # (task_mask, station_mask, worker_mask)
        self.values = [] # (state_value)
    
    def clear(self):
        del self.states[:]
        del self.actions[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]
        del self.masks[:]
        del self.values[:]
        
        # 显式释放残余对象，防 OOM 内存泄漏
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# ---------------------------------------------------------------------------
# 评估函数
# ---------------------------------------------------------------------------
def evaluate_model(env, agent, num_runs=1, temperature=None):
    """
    使用包含温度平滑的定制定向策略评估当前模型性能。
    因当前评估环境与种子已完全固定（Deterministic），单次执行即可获得稳定基线。
    
    Returns:
        makespan (float): 多次运行均值最大完工时间 
        balance_std (float): 多次运行均值站位负载的标准差
        total_reward (float): 多次运行均值有效奖励总和
    """
    if temperature is None:
        temperature = getattr(configs, 'eval_temperature', 0.0)
        
    # 评估期间必须关闭 Dropout 等机制
    agent.policy.eval()
        
    makespans = []
    balances = []
    rewards = []
    schedules = []
    durations = []
    worker_utils = []
    station_utils = []
    
    for _ in range(num_runs):
        # 验证场景绝对不可以使用任何数据扰乱！保证评估基线的绝对公平。
        state = env.reset(randomize_duration=False)
        done = False
        total_reward = 0
        device = agent.device
        
        start_time = time.time()
        while not done:
            task_mask, station_mask, worker_mask = env.get_masks()
            if task_mask.all():
                if env.try_wait_for_resources():
                     continue
                print(f"[Eval] FATAL DEADLOCK detected! Network topology restricts all remaining tasks and no future events.")
                done = True
                break
                
            # 引入验证温度的动作选择
            action_ret = agent.select_action(
                state.to(device), 
                mask_task=task_mask.to(device), 
                mask_station_matrix=station_mask.to(device),
                mask_worker=worker_mask.to(device),
                deterministic=(temperature == 0.0),
                temperature=temperature,
                is_eval=True
            )
            
            if action_ret[0] is None:
                print(f"[Eval] Agent failed to form a valid team (Worker Deadlock). Returning max penalty.")
                task_mask = torch.ones_like(task_mask) # 强制触发下方的 deadlock 终局结算
                break
                
            action, _, _, _, is_invalid = action_ret
            
            if getattr(configs, 'ablation_no_mask', False) and is_invalid:
                task_mask = torch.ones_like(task_mask) 
                break
            
            state, reward, done, _ = env.step(action)
            total_reward += reward
            
        end_time = time.time()
        
        if len(env.assigned_tasks) != env.num_tasks:
            # 强化评估时的死锁反馈，改用基于理想周期的界限，防止图表失真
            makespans.append(env.ideal_makespan * 3.0) 
            balances.append(env.ideal_station_load * 3.0)
            # 评估时的奖励衰减也与配置挂钩，设为 4 倍死锁惩罚以示严厉
            dynamic_penalty = configs.deadlock_penalty_multiplier * (env.ideal_makespan / env.mean_task_time)
            rewards.append(total_reward - (dynamic_penalty * configs.r_coef_makespan * configs.reward_scale * 4))
            schedules.append([])
            durations.append(end_time - start_time)
            worker_utils.append(0.0)
            station_utils.append(0.0)
        else:
            final_makespan = np.max(env.station_wall_clock)
            makespans.append(final_makespan) # [CRITICAL] True physical completion time!
            balances.append(np.std(env.station_loads))     # [Maintain] Use workloads for labor distribution stats
            rewards.append(total_reward)
            schedules.append(env.assigned_tasks)
            durations.append(end_time - start_time)
            
            # [新增] 计算工业核心指标 (利用率)
            worker_busy_time = 0.0
            station_busy_time = np.zeros(env.num_stations)
            for (tid, sid, team, start, end) in env.assigned_tasks:
                dur = end - start
                worker_busy_time += dur * len(team)
                if sid >= 0:
                    station_busy_time[sid] += dur
            
            w_util = worker_busy_time / (env.num_workers * final_makespan) if final_makespan > 0 else 0.0
            max_slots = getattr(configs, 'max_slots_per_station', 3)
            s_util = np.sum(station_busy_time) / (env.num_stations * max_slots * final_makespan) if final_makespan > 0 else 0.0
            
            worker_utils.append(w_util)
            station_utils.append(s_util)
        
    best_idx = np.argmin(makespans)
    return np.mean(makespans), np.mean(balances), np.mean(rewards), schedules[best_idx], np.mean(durations), np.mean(worker_utils), np.mean(station_utils)

# ---------------------------------------------------------------------------
# 训练主循环
# ---------------------------------------------------------------------------
def train(args):
    try:
        from utils.report_generator import TrainingReporter
        reporter = TrainingReporter(log_dir=getattr(configs, 'report_dir', 'results/reports'))
        last_metrics = {}
        
        print("--- 开始训练 (Starting Training) ---")
        
        # 接管顶层强化学习伪随机核心
        seed_cfg = configs.seed
        set_seed(seed_cfg)
        
        # 1. 初始化环境
        data_path = str(configs.data_file_path) if configs.data_file_path else "3000.csv"
        # 转换为绝对路径以防万一
        if not os.path.exists(data_path) and os.path.exists(os.path.join(os.getcwd(), data_path)):
             data_path = os.path.join(os.getcwd(), data_path)
             
        # [Dataset Pool] 训练环境：直接投喂整个多图混合训练集目录
        train_dir = getattr(configs, 'train_data_path_or_dir', data_path)
        print(f"训练图纸池 (Dataset Pool): {train_dir}")
        
        num_envs = getattr(configs, 'num_envs', 4) # DPPO 并行数量
        print(f"初始化 DPPO 向量化环境，并行数量: {num_envs}")
        def make_env(i):
            return AirLineEnv_Graph(data_path_or_dir=train_dir, seed=42 + i)
        vec_env = VectorEnv(make_env, num_envs=num_envs)
        env = vec_env.envs[0] # 保留一个env引用用于 fallback 和 属性查询
        
        # [Validation] 验证环境：绑定单一的稳定基准图，防止评估基准浮动
        print(f"基准评估图 (Eval Graph): {data_path}")
        eval_env = AirLineEnv_Graph(data_path_or_dir=data_path, seed=2026)
        print("环境初始化完成.")
        
        # 2. 初始化设备与模型
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"使用设备: {device}")
        
        model = HBGATPN(configs).to(device)
        print("模型已加载至设备.")
        
        # Init Agent
        # Calculate Total Timesteps for Scheduler
        total_updates = int(configs.max_episodes / configs.update_every_episodes)

        agent = PPOAgent(
            model=model,
            lr=configs.lr,
            gamma=configs.gamma,
            k_epochs=configs.k_epochs,
            eps_clip=configs.eps_clip,
            device=device,
            batch_size=configs.batch_size,
            total_timesteps=total_updates
        )

        

        print(f"Agent Initialized. Total Scheduled Updates: {total_updates}")
        
        # 3. 断点续训 (Resume Training)
        start_episode = 1
        model_dir = "checkpoints"
        os.makedirs(model_dir, exist_ok=True)
        checkpoint_path = os.path.join(model_dir, "latest_checkpoint.pth")
        
        if args.resume and os.path.exists(checkpoint_path):
            print(f"正在从 {checkpoint_path} 恢复训练...")
            try:
                checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
                if 'model_state_dict' in checkpoint:
                    agent.policy.load_state_dict(checkpoint['model_state_dict'])
                else: 
                     # Fallback if checkpoint is just a model_state_dict
                    agent.policy.load_state_dict(checkpoint)

                if 'optimizer_state_dict' in checkpoint:
                     try:
                         # 检查当前是否开启了SF，以及检查点中是否含有SF特有的 train_mode 标识
                         current_is_sf = getattr(configs, 'use_schedule_free', False)
                         param_groups = checkpoint['optimizer_state_dict'].get('param_groups', [])
                         is_sf_checkpoint = len(param_groups) > 0 and 'train_mode' in param_groups[0]
                         
                         if current_is_sf and not is_sf_checkpoint:
                             print("⚠️ 检查点中为普通 AdamW，当前开启了 ScheduleFree，已跳过优化器状态加载以防止崩溃。")
                         elif not current_is_sf and is_sf_checkpoint:
                             print("⚠️ 检查点中为 ScheduleFree，当前未开启 SF，跳过优化器状态加载。")
                         else:
                             agent.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                     except Exception as opt_e:
                         print(f"⚠️ 无法恢复优化器状态: {opt_e}")
                if 'optimizer_adam_state_dict' in checkpoint and hasattr(agent, 'optimizer_adam'):
                    agent.optimizer_adam.load_state_dict(checkpoint['optimizer_adam_state_dict'])
                
                if 'ema_model_state_dict' in checkpoint and hasattr(agent, 'ema_policy'):
                    agent.ema_policy.load_state_dict(checkpoint['ema_model_state_dict'])
                
                start_episode = checkpoint.get('episode', 0) + 1 if isinstance(checkpoint, dict) and 'episode' in checkpoint else 1
                print(f"恢复成功. 起始 Episode: {start_episode}")
            except Exception as e:
                print(f"⚠️ 恢复失败: 模型结构不匹配或缺少键值 (可能是 configs 修改了层数/维度). 跳过恢复。\\n报错信息截取: {str(e)[:100]}...")
        
        # 最佳模型记录
        best_makespan = float('inf')
        best_model_dir = os.path.join(model_dir, "bestmodel")
        os.makedirs(best_model_dir, exist_ok=True)
        best_model_path = os.path.join(best_model_dir, "best_model.pth")
        
        # 4. TensorBoard 设置
        run_name = f"ALB_PPO_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        log_dir = os.path.join(configs.log_dir, run_name)
        writer = SummaryWriter(log_dir)
        print(f"TensorBoard 日志目录: {log_dir}")
        
        memory = Memory()
        
        # 5. 训练循环参数
        max_episodes = configs.max_episodes 
        update_every_episodes = configs.update_every_episodes
        eval_freq = configs.eval_freq
        
        print(f"开始 DPPO Episode 循环 (Max: {max_episodes}, Envs: {num_envs})...")
        
        for ep in range(start_episode, configs.max_episodes + 1):
            
            agent.policy.train()
            current_temp = configs.sample_temperature
            
            curr_curriculum_episodes = configs.curriculum_episodes
            apply_noise = configs.randomize_durations if ep > curr_curriculum_episodes else False
                
            states = vec_env.reset_all(randomize_duration=apply_noise, randomize_workers=apply_noise)
            dones = [False] * num_envs
            ep_rewards = [0.0] * num_envs
            
            # 为每个环境维护独立的轨迹缓冲区
            env_memories = [Memory() for _ in range(num_envs)]
            
            max_steps = max([e.num_tasks for e in vec_env.envs]) * 2 
            
            for t in range(max_steps):
                if all(dones):
                    break
                    
                masks_list = vec_env.get_masks_all()
                active_indices = [i for i, d in enumerate(dones) if not d]
                
                # Check deadlocks
                for i in active_indices:
                    t_mask, s_mask, w_mask = masks_list[i]
                    if t_mask.all():
                        if vec_env.envs[i].try_wait_for_resources():
                            continue
                        
                        dynamic_penalty = configs.deadlock_penalty_multiplier * (vec_env.envs[i].ideal_makespan / vec_env.envs[i].mean_task_time)
                        reward = -dynamic_penalty * configs.r_coef_makespan * configs.reward_scale 
                        dones[i] = True
                        if len(env_memories[i].rewards) > 0:
                            env_memories[i].rewards[-1] += reward
                            env_memories[i].is_terminals[-1] = True
                        ep_rewards[i] += reward
                        
                active_indices = [i for i, d in enumerate(dones) if not d]
                if not active_indices:
                    break
                
                # Sequential Inference for Active Envs
                actions = [None] * num_envs
                
                for i in active_indices:
                    t_mask, s_mask, w_mask = masks_list[i]
                    
                    action, logprob, val, _, is_invalid = agent.select_action(
                        states[i].to(device), 
                        mask_task=t_mask.to(device), 
                        mask_station_matrix=s_mask.to(device),
                        mask_worker=w_mask.to(device),
                        deterministic=False,
                        temperature=current_temp
                    )
                    
                    if configs.ablation_no_mask and is_invalid:
                         dynamic_penalty = configs.deadlock_penalty_multiplier * (vec_env.envs[i].ideal_makespan / vec_env.envs[i].mean_task_time)
                         reward = -dynamic_penalty * configs.r_coef_makespan * configs.reward_scale 
                         dones[i] = True      
                         
                         env_memories[i].states.append(vec_env.envs[i].get_state_snapshot()) 
                         env_memories[i].actions.append(action)
                         env_memories[i].logprobs.append(torch.tensor(logprob).to(device) if not isinstance(logprob, torch.Tensor) else logprob)
                         env_memories[i].rewards.append(reward)
                         env_memories[i].is_terminals.append(True)
                         env_memories[i].masks.append((t_mask, s_mask, w_mask))
                         env_memories[i].values.append(torch.tensor(val).to(device) if not isinstance(val, torch.Tensor) else val)
                         ep_rewards[i] += reward
                         actions[i] = None
                    else:
                         actions[i] = action
                         
                         env_memories[i].states.append(vec_env.envs[i].get_state_snapshot()) 
                         env_memories[i].actions.append(action)
                         env_memories[i].logprobs.append(logprob)
                         env_memories[i].masks.append((t_mask, s_mask, w_mask))
                         env_memories[i].values.append(val)
                         # rewards and dones will be appended after step
                
                # Parallel Step
                next_states, step_rewards, step_dones, infos = vec_env.step_all(actions)
                
                for i in active_indices:
                    if actions[i] is not None:
                        env_memories[i].rewards.append(step_rewards[i])
                        env_memories[i].is_terminals.append(step_dones[i])
                        ep_rewards[i] += step_rewards[i]
                        dones[i] = step_dones[i]
                        states[i] = next_states[i]
            
            # Episode Summary
            avg_reward = sum(ep_rewards) / num_envs
            
            makespans = []
            for i in range(num_envs):
                ep_makespan = np.max(vec_env.envs[i].station_wall_clock) if len(vec_env.envs[i].assigned_tasks) > 0 else 0.0
                makespans.append(ep_makespan)
            avg_makespan = sum(makespans) / num_envs
                
            writer.add_scalar('Reward/Episode_Avg', avg_reward, ep)
            writer.add_scalar('Train/WallClock_Makespan_Avg', avg_makespan, ep)
            
            status_strs = ["DEADLOCK" if len(vec_env.envs[i].assigned_tasks) < vec_env.envs[i].num_tasks else "COMPLETED" for i in range(num_envs)]
            print(f"Episode {ep} | Avg Reward: {avg_reward:.2f} | Avg Makespan: {avg_makespan:.1f} | Statuses: {status_strs}")
            
            # Combine memories
            for i in range(num_envs):
                memory.states.extend(env_memories[i].states)
                memory.actions.extend(env_memories[i].actions)
                memory.logprobs.extend(env_memories[i].logprobs)
                memory.rewards.extend(env_memories[i].rewards)
                memory.is_terminals.extend(env_memories[i].is_terminals)
                memory.masks.extend(env_memories[i].masks)
                memory.values.extend(env_memories[i].values)
            
            # PPO 更新
            if ep % update_every_episodes == 0:
                try:
                    metrics = agent.update(memory, vec_env.envs[0], current_ep=ep)
                    
                    if not getattr(configs, 'use_schedule_free', False):
                        progress = min(1.0, ep / configs.max_episodes)
                        min_lr = 1e-6
                        current_lr = configs.lr - progress * (configs.lr - min_lr)
                        for param_group in agent.optimizer.param_groups:
                            param_group['lr'] = current_lr
                            
                    last_metrics = metrics
                    
                    for k, v in metrics.items():
                        writer.add_scalar(k, v, ep)
                            
                except RuntimeError as e:
                    if "out of memory" in str(e) or "OOM" in str(e):
                        print(f"\n⚠️ [OOM 防护] 显存不足，自动清理缓存并跳过本轮更新 (Episode {ep})")
                        import gc
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    else:
                        raise e
                finally:
                    memory.clear()
                    
                # [Dataset Pool] 交替课程学习：按设定的 PPO Update 频率切换图纸
                current_update_count = ep // update_every_episodes
                if current_update_count % getattr(configs, 'switch_dataset_every_updates', 1) == 0:
                    if len(env.dataset_pool) > 1:
                        import random
                        next_idx = random.randint(0, len(env.dataset_pool) - 1)
                        env.switch_dataset(next_idx)
                        print(f"      🔄 [Alternating Training] 已切图至: {env.dataset_pool[next_idx]['file_path']} (Nodes: {env.num_tasks})")
                
            # 定期评估与保存
              # [Validation Strategy]
            if ep % configs.eval_freq == 0:
                makespan, balance, eval_reward, best_sch, eval_duration, w_util, s_util = evaluate_model(eval_env, agent, num_runs=1, temperature=configs.eval_temperature)
                
                reporter.add_record(ep, makespan, balance, w_util, s_util, best_sch, eval_reward)
                
                print(f"Epoch {ep:04d} [EVAL] | Makespan: {makespan:.2f} \t| Balance Std: {balance:.2f} \t| W-Util: {w_util*100:.1f}% \t| S-Util: {s_util*100:.1f}%")
                
                # 记录 Station Attention Weights
                # 监控 Critic 的注意力分布 (Gaze Variance)
                if configs.use_attention_critic:
                     s_var = getattr(agent.policy, 'last_s_var', 0.0)
                     writer.add_scalar('Critic/Gaze_Variance', s_var, ep)
                     print(f"      -> [Critic Gaze Variance]: {s_var:.6f}")
                
                writer.add_scalar('Eval/WallClock_Makespan', makespan, ep)
                writer.add_scalar('Eval/Workload_Balance_Std', balance, ep)
                writer.add_scalar('Eval/Average_Return', eval_reward, ep)
                writer.add_scalar('Eval/Inference_Time_sec', eval_duration, ep)
                writer.add_scalar('Eval/Worker_Utilization', w_util, ep)
                writer.add_scalar('Eval/Station_Utilization', s_util, ep)
                
                # Save Latest
                save_dict = {
                    'episode': ep,
                    'model_state_dict': agent.policy.state_dict(),
                    'optimizer_state_dict': agent.optimizer.state_dict()
                }
                if hasattr(agent, 'optimizer_adam'):
                    save_dict['optimizer_adam_state_dict'] = agent.optimizer_adam.state_dict()
                if hasattr(agent, 'ema_policy'):
                    save_dict['ema_model_state_dict'] = agent.ema_policy.state_dict()
                
                torch.save(save_dict, checkpoint_path)
                
                # Save Best
                if makespan < best_makespan:
                    best_makespan = makespan
                    torch.save(agent.policy.state_dict(), best_model_path)
                    print(f"NNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNew Best Model Saved! Makespan: {best_makespan}")
                    
                    # [Real-time Tracer] 实时快照抓拍最好成绩的排单策略
                    trace_dir = "checkpoints/eval_traces"
                    os.makedirs(trace_dir, exist_ok=True)
                    trace_path = os.path.join(trace_dir, "best_schedule_trace.txt")
                    with open(trace_path, "w", encoding="utf-8") as f:
                        for (tid, sid, team, start, end) in best_sch:
                            f.write(f"Station: {sid} \t| Task: {tid:04d} \t| Team: {team} \t| Start: {start:.1f} \t| End: {end:.1f}\n")
                            
                    if best_sch:
                        tasks_data = []
                        for (tid, sid, team, start, end) in best_sch:
                             tasks_data.append({
                                 'TaskID': tid,
                                 'StationID': sid + 1,
                                 'Team': str(team),
                                 'Start': start,
                                 'End': end,
                                 'Duration': end - start
                             })
                        import pandas as pd
                        df = pd.DataFrame(tasks_data)
                        df.to_csv(os.path.join(trace_dir, f"Ep_{ep}_Best_Schedule.csv"), index=False)
                        from utils.visualization import plot_gantt
                        try:
                            plot_gantt(best_sch, os.path.join(trace_dir, f"Ep_{ep}_Gantt.png"))
                            print(f"📸 Real-time Schedule Trace exported to {trace_dir}/Ep_{ep}_Gantt.png")
                        except Exception as e:
                            pass
                        
                # 生成阶段性报告
                if ep > 0 and ep % getattr(configs, 'generate_report_every_episodes', 100) == 0:
                    reporter.generate_report(current_ep=ep, metrics_dict=last_metrics)
        # =======================================================================
        # 6. 训练结束 - 终局性能测评与基线对比 (End of Training Evaluation)
        # =======================================================================
        print("\n" + "="*50)
        print("🎉 强化学习训练循环已结束！开始获取最强方案对比基线。")
        print("="*50)
        
        # 加载最好验证参数
        if os.path.exists(best_model_path):
             print(f"加载训练历史上最好的验证模型用于最终推演: {best_model_path}")
             try:
                 model.load_state_dict(torch.load(best_model_path, map_location=device))
             except RuntimeError as e:
                 print(f"⚠️ 警告: 历史最佳模型 ({best_model_path}) 的结构与当前配置不匹配，无法加载。将继续使用当前最新的训练结果进行推演！")
             
        # 配置 PPO 最终推演
        print("\n>>> [1/2] 开始执行 PPO Agent 的终局推演...")
        # 重新实例环境，避免脏数据
        eval_env = AirLineEnv_Graph(data_path=data_path, seed=2026)
        ppo_makespan, ppo_balance, _, ppo_assigned, ppo_duration = evaluate_model(eval_env, agent, num_runs=1, temperature=configs.eval_temperature)
        
        # 配置 GA 基准对抗
        print("\n>>> [2/2] 开始执行 Genetic Algorithm (GA) 基线推演...")
        ga_env = AirLineEnv_Graph(data_path=data_path, seed=2026)
        ga_scheduler = GeneticAlgorithmScheduler(ga_env, pop_size=30, max_gen=20)
        ga_start = time.time()
        ga_makespan, ga_balance, ga_assigned = ga_scheduler.run()
        ga_duration = time.time() - ga_start
        
        # --- 报表总结生成 ---
        print("\n" + "#"*60)
        print("🚀 终局对比结果报告 (PPO vs GA) 🚀")
        print(f"指标说明：Makespan/Balance (越小越好), 推理耗时 (越快越好)")
        print("-" * 60)
        print(f"| 模型算法类型          | Makespan (h) | Balance Std | 推理耗时 (秒) |")
        print(f"|-----------------------|--------------|-------------|---------------|")
        print(f"| 经典运筹学: (GA 基线) | {ga_makespan:12.2f} | {ga_balance:11.2f} | {ga_duration:13.4f} |")
        print(f"| 强化学习: (HB-GAT-PN) | {ppo_makespan:12.2f} | {ppo_balance:11.2f} | {ppo_duration:13.4f} |")
        print("#"*60 + "\n")
        
        # 导出最佳 PPO 与 GA 细节到各自的文件夹及画图
        output_dir_ppo = os.path.join("results", "PPO")
        output_dir_ga = os.path.join("results", "GA")
        os.makedirs(output_dir_ppo, exist_ok=True)
        os.makedirs(output_dir_ga, exist_ok=True)
        
        def save_schedule(tasks, prefix_name, target_dir):
            if not tasks: return
            tasks_data = []
            for (tid, sid, team, start, end) in tasks:
                 tasks_data.append({
                     'TaskID': tid,
                     'StationID': sid + 1,
                     'Team': str(team),
                     'Start': start,
                     'End': end,
                     'Duration': end - start
                 })
            df = pd.DataFrame(tasks_data)
            df.to_csv(os.path.join(target_dir, f"{prefix_name}_schedule.csv"), index=False)
            plot_gantt(tasks, os.path.join(target_dir, f"{prefix_name}_gantt.png"))
            
        print(f"正在向目录 ./results/PPO 与 ./results/GA 保存排程细节与甘特图...")
        save_schedule(ppo_assigned, "PPO_Final", output_dir_ppo)
        save_schedule(ga_assigned, "GA_Baseline", output_dir_ga)
        print("所有流程圆满结束！")

    except KeyboardInterrupt:
        print("Training interrupted by user.")
    except Exception as e:
        traceback.print_exc()

if __name__ == "__main__":
    from args_parser import get_base_parser
    parser = get_base_parser()
    args = parser.parse_args()
    
    # 动态写入 configs 对象，由于各处都会 import configs，可实现全局透传
    setattr(configs, 'ablation_no_gat', args.ablation_no_gat)
    setattr(configs, 'ablation_no_pointer', args.ablation_no_pointer)
    setattr(configs, 'ablation_no_mask', args.ablation_no_mask)
    setattr(configs, 'data_file_path', args.data_path)
    setattr(configs, 'seed', args.seed)
    setattr(configs, 'max_episodes', args.max_episodes)
    
    train(args)
