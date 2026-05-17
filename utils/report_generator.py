import os
import datetime

class TrainingReporter:
    def __init__(self, log_dir="results/reports"):
        self.log_dir = log_dir
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)
            
        self.history = []
        
    def add_record(self, ep, makespan, balance, w_util, s_util, best_sch, eval_reward):
        self.history.append({
            'ep': ep,
            'makespan': makespan,
            'balance': balance,
            'w_util': w_util,
            's_util': s_util,
            'best_sch': best_sch,
            'eval_reward': eval_reward
        })
        
    def generate_report(self, current_ep, metrics_dict=None):
        if not self.history:
            return
            
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        report_path = os.path.join(self.log_dir, f"report_ep{current_ep}_{timestamp}.md")
        
        recent_records = self.history[-10:] # last 10 evals
        best_record = min(self.history, key=lambda x: x['makespan'])
        
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(f"# 训练自动诊断报告 (Episode {current_ep})\n\n")
            f.write(f"生成时间: {timestamp}\n\n")
            
            f.write("## 1. 环境指标与收敛情况\n")
            f.write(f"- **历史最佳 Makespan**: `{best_record['makespan']:.1f}` (出现于 Episode {best_record['ep']})\n")
            f.write(f"- **近期平均 Makespan**: `{sum(r['makespan'] for r in recent_records) / len(recent_records):.1f}`\n")
            f.write(f"- **最佳负载均衡度 (Balance Std)**: `{best_record['balance']:.2f}`\n")
            f.write(f"- **最佳工位/工人利用率**: Station `{best_record['s_util']*100:.1f}%` | Worker `{best_record['w_util']*100:.1f}%`\n\n")
            
            if metrics_dict:
                f.write("## 2. 网络健康度评估 (核心指标)\n")
                
                exp_var = metrics_dict.get('Critic/Explained_Variance', 0)
                f.write(f"- **Critic 解释方差 (Explained Variance)**: `{exp_var:.4f}`\n")
                if exp_var < 0.1:
                    f.write("  - ⚠️ **警告**: Critic 学习停滞，解释方差过低。可能遇到严重死锁或 Advantage 未归一化。\n")
                elif exp_var > 0.8:
                    f.write("  - ✅ **优秀**: Critic 能够极其精准地预测当前状态的长期价值。\n")
                else:
                    f.write("  - 🔵 **正常**: Critic 正在稳步拟合中。\n")
                    
                kl = metrics_dict.get('Policy/ApproxKL', 0)
                meltdowns = metrics_dict.get('Policy/Meltdown_Count', 0)
                f.write(f"- **近似 KL 散度 (Approx KL)**: `{kl:.4f}`\n")
                f.write(f"- **KL 熔断触发次数**: `{meltdowns}`\n")
                if meltdowns > 0:
                    f.write("  - ⚠️ **警告**: 策略更新步长过大，频繁触发早停机制，可能会导致学习陷入局部停滞。\n")
                else:
                    f.write("  - ✅ **正常**: 策略更新幅度在安全范围内。\n")
                    
                f.write("\n- **决策分支熵值 (Entropy)**:\n")
                f.write(f"  - 任务指派 (Task): `{metrics_dict.get('Entropy/Task', 0):.4f}`\n")
                f.write(f"  - 站位选择 (Station): `{metrics_dict.get('Entropy/Station', 0):.4f}`\n")
                f.write(f"  - 工人调度 (Worker): `{metrics_dict.get('Entropy/WorkerTeam', 0):.4f}`\n")
                
            f.write("\n## 3. 最佳调度分配甘特图摘要\n")
            f.write("此摘要展示了历史最佳 Makespan 对应的调度动作序列:\n\n")
            f.write("```text\n")
            
            # Simple text representation of the best schedule
            sch = best_record['best_sch']
            if sch:
                count = 0
                for (tid, sid, team, start, end) in sch:
                    if count >= 30: # limit to avoid huge reports
                        f.write("... (截断显示前 30 个操作)\n")
                        break
                    f.write(f"Station {sid} -> Task {tid} by Team {team} [{start:.1f} - {end:.1f}]\n")
                    count += 1
            else:
                f.write("暂无有效调度序列。\n")
            f.write("```\n")
            
        print(f"📄 自动生成训练诊断报告 -> {report_path}")
