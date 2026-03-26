# import pandas as pd
# import matplotlib.pyplot as plt
# import numpy as np
# import os

# def plot_experiment_results(csv_path='experiment/results.csv', save_dir='figure'):
#     if not os.path.exists(csv_path):
#         print(f"Error: 找不到数据文件 {csv_path}")
#         return
        
#     os.makedirs(save_dir, exist_ok=True)
#     df = pd.read_csv(csv_path)
    
#     # 按原始量子门数 (raw_gates) 从小到大进行排序，并重置索引
#     df = df.sort_values(by='raw_gates', ascending=True).reset_index(drop=True)
    
#     plt.rcParams['figure.dpi'] = 300
#     plt.rcParams['font.family'] = 'sans-serif'
    
#     colors = ['#4A708B', '#FF8C00', '#6E8B3D', '#CD3333']
#     labels = ['Raw (No Opt)', 'Raw + Opt', 'Decoupled', 'Decoupled + Opt']
    
#     x = np.arange(len(df['exp_id']))
#     width = 0.2  
    
#     # X轴标签：显示实验ID，并附带规模大小
#     xtick_labels = [f"Exp {int(row['exp_id'])}\n({int(row['raw_gates'])}g)" for _, row in df.iterrows()]

#     # ==========================================
#     # 图 1: CX 门数量绝对值对比 (分组柱状图)
#     # ==========================================
#     fig, ax = plt.subplots(figsize=(14, 6))
#     ax.bar(x - 1.5*width, df['raw_cx'], width, label=labels[0], color=colors[0], edgecolor='black', linewidth=0.5)
#     ax.bar(x - 0.5*width, df['raw_opt_cx'], width, label=labels[1], color=colors[1], edgecolor='black', linewidth=0.5)
#     ax.bar(x + 0.5*width, df['dec_cx'], width, label=labels[2], color=colors[2], edgecolor='black', linewidth=0.5)
#     ax.bar(x + 1.5*width, df['dec_opt_cx'], width, label=labels[3], color=colors[3], edgecolor='black', linewidth=0.5)
#     ax.set_ylabel('CX Gate Count', fontsize=12, fontweight='bold')
#     ax.set_xlabel('Experiment ID (Sorted by Initial Gate Count)', fontsize=12, fontweight='bold')
#     ax.set_title('Comparison of CX Gate Counts', fontsize=14, pad=15)
#     ax.set_xticks(x)
#     ax.set_xticklabels(xtick_labels, fontsize=9)
#     ax.legend(loc='upper left', fontsize=10, framealpha=0.9)
#     ax.grid(axis='y', linestyle='--', alpha=0.7)
#     plt.tight_layout()
#     plt.savefig(f'{save_dir}/plot_cx_count_comparison.png')
#     plt.close()

#     # ==========================================
#     # 图 2: 线路深度绝对值对比 (分组柱状图)
#     # ==========================================
#     fig, ax = plt.subplots(figsize=(14, 6))
#     ax.bar(x - 1.5*width, df['raw_depth'], width, label=labels[0], color=colors[0], edgecolor='black', linewidth=0.5)
#     ax.bar(x - 0.5*width, df['raw_opt_depth'], width, label=labels[1], color=colors[1], edgecolor='black', linewidth=0.5)
#     ax.bar(x + 0.5*width, df['dec_depth'], width, label=labels[2], color=colors[2], edgecolor='black', linewidth=0.5)
#     ax.bar(x + 1.5*width, df['dec_opt_depth'], width, label=labels[3], color=colors[3], edgecolor='black', linewidth=0.5)
#     ax.set_ylabel('Circuit Depth', fontsize=12, fontweight='bold')
#     ax.set_xlabel('Experiment ID (Sorted by Initial Gate Count)', fontsize=12, fontweight='bold')
#     ax.set_title('Comparison of Circuit Depth', fontsize=14, pad=15)
#     ax.set_xticks(x)
#     ax.set_xticklabels(xtick_labels, fontsize=9)
#     ax.legend(loc='upper left', fontsize=10, framealpha=0.9)
#     ax.grid(axis='y', linestyle='--', alpha=0.7)
#     plt.tight_layout()
#     plt.savefig(f'{save_dir}/plot_depth_comparison.png')
#     plt.close()

#     # ==========================================
#     # 图 3: 总量子门数绝对值对比 (分组柱状图)
#     # ==========================================
#     fig, ax = plt.subplots(figsize=(14, 6))
#     ax.bar(x - 1.5*width, df['raw_gates'], width, label=labels[0], color=colors[0], edgecolor='black', linewidth=0.5)
#     ax.bar(x - 0.5*width, df['raw_opt_gates'], width, label=labels[1], color=colors[1], edgecolor='black', linewidth=0.5)
#     ax.bar(x + 0.5*width, df['dec_gates'], width, label=labels[2], color=colors[2], edgecolor='black', linewidth=0.5)
#     ax.bar(x + 1.5*width, df['dec_opt_gates'], width, label=labels[3], color=colors[3], edgecolor='black', linewidth=0.5)
#     ax.set_ylabel('Total Gate Count', fontsize=12, fontweight='bold')
#     ax.set_xlabel('Experiment ID (Sorted by Initial Gate Count)', fontsize=12, fontweight='bold')
#     ax.set_title('Comparison of Total Gate Counts', fontsize=14, pad=15)
#     ax.set_xticks(x)
#     ax.set_xticklabels(xtick_labels, fontsize=9)
#     ax.legend(loc='upper left', fontsize=10, framealpha=0.9)
#     ax.grid(axis='y', linestyle='--', alpha=0.7)
#     plt.tight_layout()
#     plt.savefig(f'{save_dir}/plot_gates_comparison.png')
#     plt.close()

#     # ==========================================
#     # 提前计算所有压缩率指标 (避免除零)
#     # ==========================================
#     df['raw_cx_red'] = np.where(df['raw_cx'] > 0, (df['raw_cx'] - df['raw_opt_cx']) / df['raw_cx'] * 100, 0)
#     df['dec_cx_red'] = np.where(df['dec_cx'] > 0, (df['dec_cx'] - df['dec_opt_cx']) / df['dec_cx'] * 100, 0)
    
#     df['raw_depth_red'] = np.where(df['raw_depth'] > 0, (df['raw_depth'] - df['raw_opt_depth']) / df['raw_depth'] * 100, 0)
#     df['dec_depth_red'] = np.where(df['dec_depth'] > 0, (df['dec_depth'] - df['dec_opt_depth']) / df['dec_depth'] * 100, 0)
    
#     df['raw_gates_red'] = np.where(df['raw_gates'] > 0, (df['raw_gates'] - df['raw_opt_gates']) / df['raw_gates'] * 100, 0)
#     df['dec_gates_red'] = np.where(df['dec_gates'] > 0, (df['dec_gates'] - df['dec_opt_gates']) / df['dec_gates'] * 100, 0)

#     # ==========================================
#     # 图 4: CX 门优化压缩率 (折线图)
#     # ==========================================
#     fig, ax = plt.subplots(figsize=(12, 6))
#     ax.plot(x, df['raw_cx_red'], marker='o', markersize=8, linewidth=2, color=colors[1], label='Raw Opt Reduction (%)')
#     ax.plot(x, df['dec_cx_red'], marker='s', markersize=8, linewidth=2, color=colors[3], label='Decoupled Opt Reduction (%)')
#     ax.set_ylabel('Reduction Rate (%)', fontsize=12, fontweight='bold')
#     ax.set_xlabel('Experiment ID', fontsize=12, fontweight='bold')
#     ax.set_title('CX Gate Reduction Rate', fontsize=14, pad=15)
#     ax.set_xticks(x)
#     ax.set_xticklabels(xtick_labels, fontsize=9)
#     ax.axhline(0, color='black', linewidth=1, linestyle='--')
#     ax.legend(loc='best', fontsize=10)
#     ax.grid(True, linestyle='--', alpha=0.6)
#     plt.tight_layout()
#     plt.savefig(f'{save_dir}/plot_cx_reduction_rate.png')
#     plt.close()

#     # ==========================================
#     # 图 5: 线路深度优化压缩率 (折线图)
#     # ==========================================
#     fig, ax = plt.subplots(figsize=(12, 6))
#     ax.plot(x, df['raw_depth_red'], marker='o', markersize=8, linewidth=2, color=colors[1], label='Raw Opt Reduction (%)')
#     ax.plot(x, df['dec_depth_red'], marker='s', markersize=8, linewidth=2, color=colors[3], label='Decoupled Opt Reduction (%)')
#     ax.set_ylabel('Reduction Rate (%)', fontsize=12, fontweight='bold')
#     ax.set_xlabel('Experiment ID', fontsize=12, fontweight='bold')
#     ax.set_title('Circuit Depth Reduction Rate', fontsize=14, pad=15)
#     ax.set_xticks(x)
#     ax.set_xticklabels(xtick_labels, fontsize=9)
#     ax.axhline(0, color='black', linewidth=1, linestyle='--')
#     ax.legend(loc='best', fontsize=10)
#     ax.grid(True, linestyle='--', alpha=0.6)
#     plt.tight_layout()
#     plt.savefig(f'{save_dir}/plot_depth_reduction_rate.png')
#     plt.close()

#     # ==========================================
#     # 图 6: 总量子门数优化压缩率 (折线图)
#     # ==========================================
#     fig, ax = plt.subplots(figsize=(12, 6))
#     ax.plot(x, df['raw_gates_red'], marker='o', markersize=8, linewidth=2, color=colors[1], label='Raw Opt Reduction (%)')
#     ax.plot(x, df['dec_gates_red'], marker='s', markersize=8, linewidth=2, color=colors[3], label='Decoupled Opt Reduction (%)')
#     ax.set_ylabel('Reduction Rate (%)', fontsize=12, fontweight='bold')
#     ax.set_xlabel('Experiment ID', fontsize=12, fontweight='bold')
#     ax.set_title('Total Gate Reduction Rate', fontsize=14, pad=15)
#     ax.set_xticks(x)
#     ax.set_xticklabels(xtick_labels, fontsize=9)
#     ax.axhline(0, color='black', linewidth=1, linestyle='--')
#     ax.legend(loc='best', fontsize=10)
#     ax.grid(True, linestyle='--', alpha=0.6)
#     plt.tight_layout()
#     plt.savefig(f'{save_dir}/plot_gates_reduction_rate.png')
#     plt.close()
    
#     print(f"图表已生成并保存至 '{save_dir}' 目录下。")

# if __name__ == "__main__":
#     plot_experiment_results()



import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

def plot_large_scale_results(csv_path='experiment/results.csv', save_dir='experiment/10000-case'):
    if not os.path.exists(csv_path):
        print(f"Error: Data file {csv_path} not found.")
        return
        
    os.makedirs(save_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    
    # 数据预处理：按原始量子门数排序
    df = df.sort_values(by='raw_gates', ascending=True).reset_index(drop=True)
    x_axis = df['raw_gates']
    window_size = max(3, len(df) // 20)
    
    # 绘图全局设置
    plt.rcParams['figure.dpi'] = 300
    plt.rcParams['font.family'] = 'sans-serif'
    colors = ['#4A708B', '#FF8C00', '#6E8B3D', '#CD3333']
    labels = ['Raw (No Opt)', 'Raw + Opt', 'Decoupled', 'Decoupled + Opt']
    
    def plot_trend_with_scatter(ax, y_data_list, ylabel, title):
        for i, y_data in enumerate(y_data_list):
            ax.scatter(x_axis, y_data, color=colors[i], alpha=0.15, s=10)
            trend = y_data.rolling(window=window_size, min_periods=1, center=True).mean()
            
            # 调整线型与透明度，避免 Raw 与 Decoupled 趋势线完全重合导致遮挡
            if i == 2:
                ax.plot(x_axis, trend, color=colors[i], linewidth=3, linestyle='--', alpha=0.9, label=labels[i])
            elif i == 0:
                ax.plot(x_axis, trend, color=colors[i], linewidth=3, alpha=0.7, label=labels[i])
            else:
                ax.plot(x_axis, trend, color=colors[i], linewidth=2.5, label=labels[i])
                
        ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        ax.set_xlabel('Initial Circuit Size (Total Raw Gates)', fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, pad=15)
        ax.legend(loc='upper left', fontsize=10, framealpha=0.9)
        ax.grid(True, linestyle='--', alpha=0.6)

    # 1. 绝对物理指标绘图
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_trend_with_scatter(ax, [df['raw_cx'], df['raw_opt_cx'], df['dec_cx'], df['dec_opt_cx']], 
                            'CX Gate Count', 'CX Gate Count Scaling vs. Initial Circuit Size')
    plt.tight_layout(); plt.savefig(f'{save_dir}/plot_cx_scaling.png'); plt.close()

    fig, ax = plt.subplots(figsize=(10, 6))
    plot_trend_with_scatter(ax, [df['raw_depth'], df['raw_opt_depth'], df['dec_depth'], df['dec_opt_depth']], 
                            'Circuit Depth', 'Circuit Depth Scaling vs. Initial Circuit Size')
    plt.tight_layout(); plt.savefig(f'{save_dir}/plot_depth_scaling.png'); plt.close()

    fig, ax = plt.subplots(figsize=(10, 6))
    plot_trend_with_scatter(ax, [df['raw_gates'], df['raw_opt_gates'], df['dec_gates'], df['dec_opt_gates']], 
                            'Total Gate Count', 'Total Gate Count Scaling vs. Initial Circuit Size')
    plt.tight_layout(); plt.savefig(f'{save_dir}/plot_gates_scaling.png'); plt.close()

    # 2. 相对优化率指标计算 (以 Raw 为基准)
    metrics = ['cx', 'depth', 'gates']
    for m in metrics:
        raw_col = f'raw_{m}'
        df[f'{m}_route_A_red'] = np.where(df[raw_col] > 0, (df[raw_col] - df[f'raw_opt_{m}']) / df[raw_col] * 100, 0)
        df[f'{m}_route_B_red'] = np.where(df[raw_col] > 0, (df[raw_col] - df[f'dec_opt_{m}']) / df[raw_col] * 100, 0)
        df[f'{m}_decouple_diff'] = np.where(df[raw_col] > 0, (df[raw_col] - df[f'dec_{m}']) / df[raw_col] * 100, 0)

    def plot_advanced_reduction_trend(y_route_A, y_route_B, y_diff, ylabel, title, save_name):
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.scatter(x_axis, y_route_A, color=colors[1], alpha=0.15, s=10)
        ax.scatter(x_axis, y_route_B, color=colors[3], alpha=0.15, s=10)
        ax.scatter(x_axis, y_diff, color='gray', alpha=0.15, s=10)
        
        trend_A = y_route_A.rolling(window=window_size, min_periods=1, center=True).mean()
        trend_B = y_route_B.rolling(window=window_size, min_periods=1, center=True).mean()
        trend_diff = y_diff.rolling(window=window_size, min_periods=1, center=True).mean()
        
        ax.plot(x_axis, trend_A, color=colors[1], linewidth=2.5, label='Route A Benefit (Raw $\\rightarrow$ Raw+Opt)')
        ax.plot(x_axis, trend_B, color=colors[3], linewidth=2.5, label='Route B Benefit (Raw $\\rightarrow$ Dec+Opt)')
        ax.plot(x_axis, trend_diff, color='gray', linewidth=2, linestyle=':', label='Decoupling Overhead (Raw $\\rightarrow$ Dec)')
        
        ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        ax.set_xlabel('Initial Circuit Size (Total Raw Gates)', fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, pad=15)
        ax.axhline(0, color='black', linewidth=1, linestyle='--')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.6)
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/{save_name}')
        plt.close()

    # 3. 相对优化率绘图
    plot_advanced_reduction_trend(df['cx_route_A_red'], df['cx_route_B_red'], df['cx_decouple_diff'], 
                                  'Reduction Rate vs Raw Baseline (%)', 'CX Gate Optimization Efficiency vs Baseline', 'plot_cx_reduction_trend.png')
    plot_advanced_reduction_trend(df['depth_route_A_red'], df['depth_route_B_red'], df['depth_decouple_diff'], 
                                  'Reduction Rate vs Raw Baseline (%)', 'Circuit Depth Optimization Efficiency vs Baseline', 'plot_depth_reduction_trend.png')
    plot_advanced_reduction_trend(df['gates_route_A_red'], df['gates_route_B_red'], df['gates_decouple_diff'], 
                                  'Reduction Rate vs Raw Baseline (%)', 'Total Gates Optimization Efficiency vs Baseline', 'plot_gates_reduction_trend.png')

    print(f"Data processing and plotting completed. Files saved to '{save_dir}'.")

if __name__ == "__main__":
    plot_large_scale_results()