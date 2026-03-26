import numpy as np
from Cir import *
import time
import random
from qiskit import QuantumCircuit,qasm2, transpile
import cProfile
from IPython.display import display, HTML,Image
from PIL import Image as PILImage
import networkx as nx
import copy
from qiskit.circuit.library.standard_gates import HGate,U1Gate,U3Gate
from qiskit.quantum_info.operators import Operator
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Statevector
from qiskit.circuit import CircuitInstruction

import itertools

to_test = False

import warnings

warnings.simplefilter("ignore")


def swap_two_gate(n,g0,g1):
    "g0在左，g1在右"
    cir_temp = Circuit(n,[]) # 创建一个空的临时线路用于存放结果

# 规则1. 同位点门的合并与抵消   

    # 控制条件完全相同，且目标比特也完全相同
    if g0.q_c==g1.q_c and g0.q_t==g1.q_t:
        if np.allclose(np.dot(g1.para,g0.para),np.eye(2)):# 如果相乘等于单位矩阵，说明两门刚好互逆可消
            return cir_temp,True
        else: # 如果不互逆，就把它们的矩阵乘起来合并成一个新的门 U
            u = np.dot(g1.para,g0.para)
            g = Gate(g0.name,g0.q_c,g0.q_t,u) 
            cir_temp.data=[g]
            return cir_temp,True
        
    #某处控制条件或目标比特不同:
    com_q_c = [k for k in g0.q_c if k in g1.q_c]  # 找出两个门共同拥有的控制比特集合
    c = [abs(g0.q_c[k]-g1.q_c[k]) for k in com_q_c]   # 对于每个共同控制比特，比较它们的控制条件是否相同，得到一个列表c，其中1表示不同，0表示相同

####-----------处理特殊情况

# 规则2. 双控制条件差异的分解展开

    if 'x' in g0.name and 'x' in g1.name:  #如果都是x门，某两处控制条件不同
        if sum(c)==2 and set(g0.q_c.keys())==set(g1.q_c.keys()) and g0.q_t==g1.q_t:# 找到那两个触发条件相反的控制比特的索引位置 p0 和 p1
            p0 = c.index(1)     
            p1 = p0+1+c[p0+1:].index(1) 
            cond0={p0:1} 
            cond1={p1:1}
            for k in g0.q_c:
                if k!=p0 and k!=p1:
                    cond0[k] = g0.q_c[k]
                    cond1[k] = g0.q_c[k]
            g00 = Gate('x',cond0,g0.q_t,g0.para)
            g11 = Gate('x',cond1,g1.q_t,g1.para) #  构造两个新的门 g00 和 g11，它们的控制条件分别是原来门的控制条件加上一个新的条件，表示在那个位置上取反
            cir_temp.data.append(g00)
            cir_temp.data.append(g11)
            if g0.q_c[com_q_c[p0]]==g0.q_c[com_q_c[p1]]:
                g = Gate('x',{},g1.q_t,g1.para)
                cir_temp.data.append(g)
            return cir_temp,True
        # if len(g0.q_c)==len(g1.q_c)==1:
        #     if g0.q_t in g1.q_c:
        #         cir_temp.data.append(g1)
        #         g = Gate('x',g0.q_c,g1.q_t)
        #         cir_temp.data.append(g)
        #         cir_temp.data.append(g0)
        #         return cir_temp,True
        #     if g1.q_t in g0.q_c:
        #         cir_temp.data.append(g1)
        #         g = Gate('x',g1.q_c,g0.q_t)
        #         cir_temp.data.append(g)
        #         cir_temp.data.append(g0)
        #         return cir_temp,True
                
    Z=np.array([[1,0],[0,-1]])
    if 'p' in g0.name and 'p' in g1.name: # 处理两个受控 P门（相位门）的布尔合并
        if sum(c)==2 and set(g0.q_c.keys())==set(g1.q_c.keys()) and g0.q_t==g1.q_t and np.allclose(g0.para,Z) and np.allclose(g1.para,Z): #都是p,某两处控制条件不同
            p0 = c.index(1)
            p1 = p0+1+c[p0+1:].index(1)
            cond0={p0:1}
            cond1={p1:1}
            for k in g0.q_c:
                if k!=p0 and k!=p1:
                    cond0[k] = g0.q_c[k]
                    cond1[k] = g0.q_c[k]
            g00 = Gate('p',cond0,g0.q_t,g0.para)
            g11 = Gate('p',cond1,g1.q_t,g1.para)
            cir_temp.data.append(g00)
            cir_temp.data.append(g11)
            if g0.q_c[com_q_c[p0]]==g0.q_c[com_q_c[p1]]:
                g = Gate('p',{},g1.q_t,g1.para)
                cir_temp.data.append(g)
            return cir_temp,True


# 规则3. 特殊对易关系与相位反冲 (Phase Kickback)    

    if 'x' in g0.name and 'p' in g1.name and np.allclose(g1.para,Z) and len(g0.q_c)==len(g1.q_c)==1 and g1.q_t in g0.q_c: 
    # X门和P门交错的情况（Phase Kickback 相位反冲/对易关系处理）
    # 如果左边是X，右边是P(Z门)，都是单控门，且P的目标位恰好是X的控制位
        cir_temp.data.append(g1) # 把 g1(P门) 移到前面
        g = Gate('p',{},g1.q_t,Z) # 补偿一个额外的无控制P门
        cir_temp.data.append(g0) # 再放 g0(X门)
        return cir_temp,True
    if 'x' in g1.name and 'p' in g0.name and np.allclose(g0.para,Z) and len(g0.q_c)==len(g1.q_c)==1 and g0.q_t in g1.q_c:
        cir_temp.data.append(g1)
        g = Gate('p',{},g0.q_t,Z)
        cir_temp.data.append(g0)
        return cir_temp,True

####-----------处理一般情况


# 规则4. 物理无交集的平凡对易

    #仅控制比特相交或完全不相交
    if g0.q_t!=g1.q_t and not g0.q_t in g1.q_c and not g1.q_t in g0.q_c:
        cir_temp.data = [g1,g0]
        return cir_temp,True


# 规则5. 单一控制条件相反的布尔降维  
  
    if sum(c)>0:#某处控制条件不同
        if sum(c)==1 and set(g0.q_c.keys())==set(g1.q_c.keys()) and g0.q_t==g1.q_t and np.allclose(g0.para,g1.para):#比特相同，某一处控制条件不同
            # 这就是 A*B + A*!B = A 的逻辑
            # 提取出相同的控制条件 cond，把那个相反的控制位删掉
            cond = {k:g0.q_c[k] for k in g0.q_c if g0.q_c[k]==g1.q_c[k]}
            g = Gate(g0.name,cond,g0.q_t,g0.para)
            cir_temp.data.append(g)
            return cir_temp,True
        cir_temp.data = [g1,g0]
        return cir_temp,True


# 规则6. 厄米门的控制位差分代换：当两个这样的门目标比特相同且矩阵相同，且 g_0 的控制条件比 g_1 多出一个比特时，可以将 g_0 替换为一个新的门，其在多出的那个控制比特上的触发条件被翻转。反之亦然

    if g0.q_t==g1.q_t and np.allclose(g0.para,g1.para) and np.allclose(np.dot(g0.para,g0.para),np.eye(2)):
        if len(g0.q_c)==len(g1.q_c)+1: #控制条件相同但差一个比特
            q = [k for k in g0.q_c]
            cond={}
            for k in q:
                if k in g1.q_c:
                    cond[k] = g0.q_c[k]
                else:
                    cond[k] = 1-g0.q_c[k]
            g = Gate(g0.name,cond,g0.q_t,g0.para)
            cir_temp.data.append(g)
            return cir_temp,True
        if len(g1.q_c)==len(g0.q_c)+1: #控制条件相同但差一个比特
            q = [k for k in g1.q_c]
            cond={} 
            for k in q:
                if k in g0.q_c:
                    cond[k] = g1.q_c[k]
                else:
                    cond[k] = 1-g1.q_c[k]
            g = Gate(g1.name,cond,g1.q_t,g1.para)
            cir_temp.data.append(g)
            return cir_temp,True

# 规则7. 包含控制子集时的基变换： 
# 如果 g_0 的控制条件是 g_1 的严格子集，这意味着只要 g_1 被触发，g_0 必然已经被触发。为了让 g_1 冒泡到前面，
# 可以通过基变换重构 g_0。返回的序列变为 [g1, g_{new}]，其中新门的酉矩阵演化为 U_{new} = U_1 U_0 U_1^\dagger。

    if set(g0.q_c.keys()).issubset(set(g1.q_c.keys())):
        u = np.dot(g1.para,np.dot(g0.para,g1.para.T.conj()))
        g = Gate(g1.name,g1.q_c,g1.q_t,u)
        cir_temp.data = [g1,g]
        return cir_temp,True
    
    # 如果以上所有优化规则都不满足，说明这两个门不能交换也不能合并    
    cir_temp.data = [g0,g1]
    return cir_temp,False

# cc = QuantumCircuit(5)

# cc.mcp(np.pi,[3],2,ctrl_state = '1')
# cc.mcp(np.pi,[4,3],2,ctrl_state = '11')
# print(cc)
# c,res = swap_two_gate(5,cc.data[0],cc.data[1])
# print(res)
# c.draw('mpl')





def swap_a_gate_to_head(cir_l,g):
    n=cir_l.num_qubits 
    cir_new = Circuit(n,[])  # 初始化新线路
    if len(cir_l.data)==0:    # 如果原有线路是空的，直接把门加进去
        cir_new.data.append(g)
        return cir_new,True
    for k in range(len(cir_l.data)-1,-1,-1):     # 从线路的最右边（最后一个门）开始，逆序向左遍历
        cir_t,res = swap_two_gate(n,cir_l.data[k],g)    # 让已有线路中的门 cir_l.data[k] 尝试与新门 g 进行交换/合并
        if not res:
            cir_new.data=cir_l.data[:k]+cir_t.data+cir_new.data
            return cir_new,res
        if k!=0:
            if len(cir_t.data)==0:
                cir_new.data = cir_l.data[:k]+cir_new.data
                break
            g = cir_t.data.pop(0)
        cir_new.data = cir_t.data+cir_new.data       
    return cir_new,True


def mcu_opt_pass(cir):
    n2 = cir.num_qubits
    cir_l = Circuit(n2,[]) 
    for g in cir.data: # 遍历未优化的原始线路中的每一个门
        cir_t,res = swap_a_gate_to_head(cir_l,g)  # 像插扑克牌一样，把新抽到的门往已经排好的序列左边尽量插
        cir_l = cir_t  # 更新优化后的线路
    return cir_l

g0 = Gate('mcx',{7:0,6:1,5:1,4:1,3:1,2:1,1:1},0)
g1 = Gate('mcx',{7:1,6:1,5:1,4:1,3:1,2:1,1:1},0)
g2 = Gate('mcx',{6:0,5:1,4:1,3:1,2:1,1:1},0)
cir = Circuit(8,[g0,g1,g2])
cir_qis = cir.to_qis_cir()
cir_qis.draw()


cir_opt = mcu_opt_pass(cir)
cir_qis2 = cir_opt.to_qis_cir()
cir_qis2.draw()


target_basis = ['u3', 'cx']
optimized_qc = transpile(
    cir_qis,
    basis_gates=target_basis,  # 编译到目标基础门
    optimization_level=3,     # 最高级别优化
    # coupling_map=[[0,1], [1,2]],  # 量子比特连接约束
    seed_transpiler=42        # 固定随机种子，保证结果可复现
)
print(len(optimized_qc),optimized_qc.count_ops().get('cx', 0))


optimized_qc2 = transpile(
    cir_qis2,
    basis_gates=target_basis,  # 编译到目标基础门
    optimization_level=3,     # 最高级别优化
    # coupling_map=[[0,1], [1,2]],  # 量子比特连接约束
    seed_transpiler=42        # 固定随机种子，保证结果可复现
)
print(len(optimized_qc2),optimized_qc2.count_ops().get('cx', 0))