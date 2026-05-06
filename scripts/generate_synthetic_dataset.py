"""
合成数据集生成工具。
基于模板数据集（如 715.csv），通过随机删除和插入节点的方式生成变体数据集。
用于测试数据加载管线在非标准拓扑下的鲁棒性。
运行方式: python scripts/generate_synthetic_dataset.py
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import numpy as np
import random
import re
import traceback
import networkx as nx

def get_active_ancestors(node, drop_set, pred_map, memo, visited):
    if node in visited:
        return set()
    visited.add(node)
    if node in memo:
        return memo[node]
    if node not in pred_map or not pred_map[node]:
        return {node} if node not in drop_set else set()
    active_preds = set()
    for p in pred_map[node]:
        if p in drop_set:
            active_preds.update(get_active_ancestors(p, drop_set, pred_map, memo, visited.copy()))
        else:
            active_preds.add(p)
    memo[node] = active_preds
    return active_preds

def generate(template_path, target_length, seed):
    np.random.seed(seed)
    random.seed(seed)
    df = pd.read_csv(template_path, dtype=str)
    df['类型'] = df['类型'].astype(int)
    df['加工时间/h'] = df['加工时间/h'].astype(float)
    
    pred_map = {}
    for idx, row in df.iterrows():
        node_id = str(row['AO号']).strip()
        preds_str = str(row.get('紧前工序AO号', ''))
        preds_list = []
        if pd.notna(preds_str) and preds_str.lower() not in ['nan', 'none', '', '0']:
            for p in re.split(r'[,，]', preds_str):
                p = p.strip()
                if p: preds_list.append(p)
        pred_map[node_id] = preds_list

    type2_indices = df[df['类型'] == 2].index.tolist()
    current_type2_len = len(type2_indices)
    
    base_drop = current_type2_len - target_length
    num_to_drop = base_drop + random.randint(5, 20)
    num_to_add = num_to_drop - base_drop
    
    drop_indices = np.random.choice(type2_indices, num_to_drop, replace=False)
    drop_set = set(df.loc[drop_indices, 'AO号'].str.strip())
    df = df.drop(drop_indices)
    
    memo = {}
    for idx, row in df.iterrows():
        node_id = str(row['AO号']).strip()
        new_preds = set()
        for p in pred_map.get(node_id, []):
            if p in drop_set:
                new_preds.update(get_active_ancestors(p, drop_set, pred_map, memo, set()))
            else:
                new_preds.add(p)
        if new_preds:
            df.at[idx, '紧前工序AO号'] = ','.join(sorted(list(new_preds)))
        else:
            df.at[idx, '紧前工序AO号'] = ''
            
    current_edges = []
    for idx, row in df.iterrows():
        node_id = str(row['AO号']).strip()
        preds_str = str(row.get('紧前工序AO号', ''))
        if pd.notna(preds_str) and preds_str.lower() not in ['nan', 'none', '', '0']:
            for p in re.split(r'[,，]', preds_str):
                p = p.strip()
                if p: current_edges.append((p, node_id, idx))
                
    new_rows = []
    added_count = 0
    while added_count < num_to_add and len(current_edges) > 0:
        edge_idx = random.randint(0, len(current_edges) - 1)
        node_A, node_B, df_idx_B = current_edges.pop(edge_idx)
        node_N = f"RAND-N{random.randint(1000, 99999)}-{added_count}"
        
        new_row = {
            'AO号': node_N,
            '类型': 2,
            '紧前工序AO号': node_A,
            '需求人数': '2',
            '加工时间/h': 1.0,
            '限定站位': '',
            '部位容量': ''
        }
        new_rows.append(new_row)
        
        b_preds_str = str(df.at[df_idx_B, '紧前工序AO号'])
        b_preds_list = [p.strip() for p in re.split(r'[,，]', b_preds_str) if p.strip()]
        
        if node_A in b_preds_list:
            b_preds_list.remove(node_A)
            b_preds_list.append(node_N)
            df.at[df_idx_B, '紧前工序AO号'] = ','.join(b_preds_list)
        added_count += 1
        
    if new_rows:
        df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
        
    G2 = nx.DiGraph()
    for idx, row in df.iterrows():
        u = str(row['AO号']).strip()
        G2.add_node(u)
        preds_str = str(row.get('紧前工序AO号', ''))
        for p in re.split(r'[,，]', preds_str):
            p = p.strip()
            if p:
                G2.add_edge(p, u)
    try:
        list(nx.topological_sort(G2))
        return True
    except nx.NetworkXUnfeasible:
        cycle = nx.find_cycle(G2, orientation="original")
        print(f"Cycle in seed {seed}:", cycle)
        return False

if __name__ == "__main__":
    fails = 0
    for i in range(100):
        if not generate('data/715.csv', random.randint(200, 500), i):
            fails += 1
    print(f"Total fails: {fails}/100")
