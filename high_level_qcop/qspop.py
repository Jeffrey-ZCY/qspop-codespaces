import numpy as np
from TDD.TDD import TDD, Ini_TDD,Clear_TDD,set_index_order,get_unique_table_num,set_root_of_unit,get_count,cont,renormalize,Slicing2,Slicing,get_index_order
from TDD.TDD_Q import cir_2_tn,get_real_qubit_num,add_trace_line,add_inputs,add_outputs,gen_cir
from TDD.TN import Index,Tensor,TensorNetwork
import time
import random
from qiskit import QuantumCircuit,qasm2
import cProfile
from IPython.display import display, HTML,Image
# from PIL import Image
from PIL import Image as PILImage
import networkx as nx
import copy
from qiskit.circuit.library.standard_gates import HGate,U1Gate,U3Gate
from qiskit.quantum_info.operators import Operator
from qiskit.circuit.library import UnitaryGate,MCXGate
from qiskit.qasm3 import dumps,loads
from Pre import *
from Pre import get_dd_from_state_vec
from util import TDDExtractor
from cirop import CircuitOptimizer
from qiskit import transpile
import os
import csv

to_test = False

def state_pre(tdd):

    if tdd.node.key==-1:
        return Circuit(0,[]),1
    n = tdd.node.key+1
    cir = Circuit(n,[])

    the_map=tdd.map
    while the_map.level>-1:
        idx = the_map.level
        q = int(tdd.key_2_index[idx][1:])
        if the_map.x==1:
            # cir.x(q)
            cir.data.append(Gate('x',{},q))
        if the_map.rotate>0:
            # cir.p(np.pi/4*(8-the_map.rotate),q) 
            cir.data.append(Gate('p',{},q,np.pi/4*(8-the_map.rotate)))
        the_map=the_map.father

    u = tdd.node
    the_map = u.out_maps[1]
    while the_map.level>-1:
        q1 = u.key
        idx = the_map.level
        q = int(tdd.key_2_index[idx][1:])
        if the_map.x==1:
            # cir.cx(q1,q)
            cir.data.append(Gate('x',{q1:1},q))
        if the_map.rotate>0:
            # cir.cp(np.pi/4*(8-the_map.rotate),q1,q)
            cir.data.append(Gate('p',{q1:1},q,np.pi/4*(8-the_map.rotate)))
        the_map=the_map.father

    bran_tdd = get_branch_dd(u,0)
    cir_end_t0, hold_prob0 = state_pre(bran_tdd)
    
    if tdd.node.successor[0]!=tdd.node.successor[1]:
        bran_tdd = get_branch_dd(u,1)
        cir_end_t1, hold_prob1 = state_pre(bran_tdd)
        cir_end_t0 = get_controlled_circuit2(cir_end_t0,{u.key:0},1)
        cir_end_t1 = get_controlled_circuit2(cir_end_t1,{u.key:1},1)
        cir.data+=cir_end_t0.data
        cir.data+=cir_end_t1.data
    else:
        cir.data+=cir_end_t0.data
        hold_prob1 = hold_prob0
        
    w0 = u.out_weight[0]*hold_prob0
    w1 = u.out_weight[1]*hold_prob1
    a=w1/w0
    if abs(a)>1e-10:
        M = 1/np.sqrt(1+abs(a)**2)*np.array([[1,np.conj(a)],[-a,1]])
        # u3 = UnitaryGate(M)
        # cir.append(u3,[u.key])
        cir.data.append(Gate('u',{},u.key,M))
    hold_prob = w0*np.sqrt(1+abs(a)**2)
    return cir, hold_prob


def extend_tdd(tdd):
    var=[]
    q_n = tdd.node.key+tdd.node_number()
    for k1 in range(q_n):
        if not 'x'+str(k1) in var:
            var.append('x'+str(k1))
        if not 'a'+str(k1) in var:
            var.append('a'+str(k1))        
        for k in range(30*q_n):
            s ='x'+str(k1)+'_'+str(k)
            if not s in var:
                var.append(s)
            s ='y'+str(k1)+'_'+str(k)
            if not s in var:
                var.append(s)               
        if not 'y'+str(k1) in var:
            var.append('y'+str(k1))
        if not 'b'+str(k1) in var:
            var.append('b'+str(k1))        
    var.reverse()
    set_index_order(var)

    U0=np.array([1,0])
    U1=np.array([0,1])
    tdd_new = tdd.self_copy()
    for q in range(tdd.node.key+1,q_n,1):
        if q==tdd.node.key+1:
            ts=Tensor(U1,[Index('y'+str(q))],'out',[k])
        else:
            ts=Tensor(U0,[Index('y'+str(q))],'out',[k])
        tdd_new=cont(tdd_new,ts.tdd())
    return tdd_new

def is_zero_state(node):
    if node.key==0:
        return True
    if node.successor[0]!=node.successor[1]:
        return False
    if node.out_weight[0]!=1 or node.out_weight[1]!=0:
        return False
    if node.out_maps[1].level!=-1:
        return False
    return is_zero_state(node.successor[0])
    
def is_successful(tdd,n):
    if tdd.map.level!=-1:
        return False
    return is_zero_state(tdd.node)




def run_batch_experiments(num_exp, n=5, m=100, t_ratio=None, fig=True, check_equiv=False):
    """
    运行单组参数的对照实验，记录线路数据并导出 CSV。
    增加了 t_ratio 参数，并动态生成目录以防止结果覆盖。
    """
    # 动态生成本次参数组合的专属目录
    t_ratio_str = "None" if t_ratio is None else str(t_ratio)
    exp_name = f"n{n}_m{m}_tratio{t_ratio_str}_cases{num_exp}"
    base_dir = f'experiment/{exp_name}'
    
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)
        
    csv_file = f'{base_dir}/results.csv'
    headers = [
        'exp_id',
        'raw_depth', 'raw_gates', 'raw_cx',
        'raw_opt_depth', 'raw_opt_gates', 'raw_opt_cx',
        'dec_depth', 'dec_gates', 'dec_cx',
        'dec_opt_depth', 'dec_opt_gates', 'dec_opt_cx'
    ]
    
    results = []
    extractor = TDDExtractor(to_test=False)
    optimizer = CircuitOptimizer()
    target_basis = ['u3', 'cx']

    for i in range(num_exp):
        exp_id = i + 1
        exp_dir = f'{base_dir}/exp_{exp_id}'
        if not os.path.exists(exp_dir) and fig:
            os.makedirs(exp_dir)
            
        print(f"[{exp_name} | {exp_id}/{num_exp}] Generating circuit and running optimizations...")
        
        # 1. 生成随机线路与初始 TDD
        cir = gen_cir('Random_Clifford_T', n, m, t_ratio)
            
        tdd = simulate(cir, True, n)
        print("Node number & Reduced path num:", tdd.node_number(), tdd.reduced_path_num())
        tdd.show()
        if fig:
            cir.draw('mpl', filename=f'{exp_dir}/0_origin.png')

        # --- 以下逻辑与原代码保持一致 ---
        # State Preparation
        t_start = time.time()
        cir_end,_ = state_pre(tdd.self_copy())
        print('Time consumption:', time.time()-t_start)
        print('Gates num:', len(cir_end.data))

        # For verification
        cir_head = QuantumCircuit(n)
        cir_end = cir_end.to_qis_cir()
        tdd_new2 = update_tdd(tdd,cir_head,cir_end)
        tdd_new2 = renormalize(tdd_new2)
        print("Verification success:", is_successful(tdd_new2,n))
        tdd_new2.show()

        # 组 1: 不重组 (Raw)
        cir_raw, _ = state_pre(tdd.self_copy())
        
        # 组 2: 重组 (Decoupled)
        cir_x = extractor.eliminate_border_control_x(tdd.self_copy())
        cir_p = extractor.eliminate_border_control_p(tdd.self_copy())
        cir_w, _ = extractor.eliminate_weight(tdd.self_copy())
        cir_dec = Circuit(n, cir_x.data + cir_p.data + cir_w.data)
        
        # 组 3 & 4: 宏观优化
        cir_raw_opt = optimizer.mcu_opt_pass(cir_raw)
        cir_dec_opt = optimizer.mcu_opt_pass(cir_dec)
        
        # 统一转为 Qiskit 格式并编译
        qis_raw = cir_raw.to_qis_cir()
        qis_raw_opt = cir_raw_opt.to_qis_cir()
        qis_dec = cir_dec.to_qis_cir()
        qis_dec_opt = cir_dec_opt.to_qis_cir()
        
        trans_raw = transpile(qis_raw, basis_gates=target_basis, optimization_level=3, seed_transpiler=42)
        trans_raw_opt = transpile(qis_raw_opt, basis_gates=target_basis, optimization_level=3, seed_transpiler=42)
        trans_dec = transpile(qis_dec, basis_gates=target_basis, optimization_level=3, seed_transpiler=42)
        trans_dec_opt = transpile(qis_dec_opt, basis_gates=target_basis, optimization_level=3, seed_transpiler=42)

        if check_equiv:
            try:
                # 验证 1: 原始线路 vs 原始优化+编译线路
                is_raw_equiv = Operator(qis_raw).equiv(Operator(trans_raw_opt))
                # 验证 2: 重组线路 vs 重组优化+编译线路
                is_dec_equiv = Operator(qis_dec).equiv(Operator(trans_dec_opt))
                
                if is_raw_equiv:
                    print(f">>> [Raw Equivalence Passed at Exp {exp_id} <<<")
                if is_dec_equiv:
                    print(f">>> [Decoupled Equivalence Passed at Exp {exp_id} <<<")
                    
            except Exception as e:
                print(f"    [SKIP] Matrix verification skipped for Exp {exp_id} (n={n}). Reason: {e}")


        if fig:
            try:
                qis_raw.draw('mpl', filename=f'{exp_dir}/1_raw_logic.png')
                qis_raw_opt.draw('mpl', filename=f'{exp_dir}/2_raw_opt_logic.png')
                qis_dec.draw('mpl', filename=f'{exp_dir}/3_dec_logic.png')
                qis_dec_opt.draw('mpl', filename=f'{exp_dir}/4_dec_opt_logic.png')
            except MemoryError:
                print(f"Warning: Exp {exp_id} 线路过长，跳过该图绘制。")

        # 记录评估指标
        metrics = {
            'exp_id': exp_id,
            'raw_depth': trans_raw.depth(),
            'raw_gates': sum(trans_raw.count_ops().values()),
            'raw_cx': trans_raw.count_ops().get('cx', 0),
            
            'raw_opt_depth': trans_raw_opt.depth(),
            'raw_opt_gates': sum(trans_raw_opt.count_ops().values()),
            'raw_opt_cx': trans_raw_opt.count_ops().get('cx', 0),
            
            'dec_depth': trans_dec.depth(),
            'dec_gates': sum(trans_dec.count_ops().values()),
            'dec_cx': trans_dec.count_ops().get('cx', 0),
            
            'dec_opt_depth': trans_dec_opt.depth(),
            'dec_opt_gates': sum(trans_dec_opt.count_ops().values()),
            'dec_opt_cx': trans_dec_opt.count_ops().get('cx', 0)
        }
        results.append(metrics)

    # 写入 CSV
    with open(csv_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(results)
        
    print(f"\nAll experiments for {exp_name} finished. Data saved to {csv_file}")


def run_automated_experiments(n_list, m_list, t_ratio_list, cases_list, fig=False):
    """
    自动化遍历指定的实验参数网格
    """
    total_experiments = len(n_list) * len(m_list) * len(t_ratio_list) * len(cases_list)
    current_exp = 0
    
    for n in n_list:
        for m in m_list:
            for t_ratio in t_ratio_list:
                for cases in cases_list:
                    current_exp += 1
                    print(f"\n{'='*60}")
                    print(f"Starting experiment suite {current_exp}/{total_experiments}:")
                    print(f"Parameters -> n={n}, m={m}, T-ratio={t_ratio}, cases={cases}")
                    print(f"{'='*60}")
                    
                    # 调用修改后的批量执行函数
                    run_batch_experiments(num_exp=cases, n=n, m=m, t_ratio=t_ratio, fig=fig, check_equiv=False)


if __name__ == "__main__":
    # 在这里设定你需要遍历的参数网格
    n_params = [5, 10, 15]                 # 量子比特数
    m_params = [50, 100, 150]               # 门数量
    t_ratio_params = [0.1, 0.2, 0.3]   # T门比率
    cases_params = [20, 100, 1000]     # 每个参数组合跑的次数

    # 执行自动化实验
    run_automated_experiments(
        n_list=n_params, 
        m_list=m_params, 
        t_ratio_list=t_ratio_params, 
        cases_list=cases_params, 
        fig=False
    )