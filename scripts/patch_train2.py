"""
[已归档] 训练脚本 DPPO 迁移补丁 v2（基于字符串切割法的替代实现）。
与 patch_train.py 功能相同，仅在替换策略上使用 split/marker 方法代替正则表达式。
注意：此脚本为一次性迁移工具，train.py 已手动集成了 DPPO，无需再次运行。
"""
import sys
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_PATH = os.path.join(ROOT_DIR, 'train.py')

with open(TRAIN_PATH, "r", encoding="utf-8") as f:
    content = f.read()

# 1. Replace SIL import with VectorEnv import
content = content.replace("from sil_buffer import SILBuffer", "from utils.vector_env import VectorEnv")

# 2. Replace Environment Initialization
old_env_init = """        # [Dataset Pool] 训练环境：直接投喂整个多图混合训练集目录
        train_dir = getattr(configs, 'train_data_path_or_dir', data_path)
        print(f"训练图纸池 (Dataset Pool): {train_dir}")
        env = AirLineEnv_Graph(data_path_or_dir=train_dir, seed=42)"""
        
new_env_init = """        # [Dataset Pool] 训练环境：直接投喂整个多图混合训练集目录
        train_dir = getattr(configs, 'train_data_path_or_dir', data_path)
        print(f"训练图纸池 (Dataset Pool): {train_dir}")
        
        num_envs = getattr(configs, 'num_envs', 4) # DPPO 并行数量
        print(f"初始化 DPPO 向量化环境，并行数量: {num_envs}")
        def make_env(i):
            return AirLineEnv_Graph(data_path_or_dir=train_dir, seed=42 + i)
        vec_env = VectorEnv(make_env, num_envs=num_envs)
        env = vec_env.envs[0] # 用于 fallback 或属性查询"""
content = content.replace(old_env_init, new_env_init)

# 3. Use simple split to replace loop
part1_marker = "        # 初始化 SIL 名人堂 Buffer"
part2_marker = "                # [Dataset Pool] 交替课程学习：按设定的 PPO Update 频率切换图纸"

if part1_marker in content and part2_marker in content:
    idx1 = content.find(part1_marker)
    idx2 = content.find(part2_marker)
    
    if idx1 != -1 and idx2 != -1 and idx2 > idx1:
        prefix = content[:idx1]
        suffix = content[idx2:]
        
        new_loop = """        # 5. 训练循环参数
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
                    metrics = agent.update(memory, vec_env.envs[0])
                    
                    if not getattr(configs, 'use_schedule_free', False):
                        progress = min(1.0, ep / configs.max_episodes)
                        min_lr = 1e-6
                        current_lr = configs.lr - progress * (configs.lr - min_lr)
                        for param_group in agent.optimizer.param_groups:
                            param_group['lr'] = current_lr
                    
                    for k, v in metrics.items():
                        writer.add_scalar(k, v, ep)
                            
                except RuntimeError as e:
                    if "out of memory" in str(e) or "OOM" in str(e):
                        print(f"\\n⚠️ [OOM 防护] 显存不足，自动清理缓存并跳过本轮更新 (Episode {ep})")
                        import gc
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    else:
                        raise e
                finally:
                    memory.clear()
                    
"""
        content = prefix + new_loop + suffix
    else:
        print("Failed to find proper indices.")
else:
    print("Markers not found.")

with open(TRAIN_PATH, "w", encoding="utf-8") as f:
    f.write(content)
print("Successfully patched train.py")
