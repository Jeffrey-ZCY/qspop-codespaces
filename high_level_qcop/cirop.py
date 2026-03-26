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

class CircuitOptimizer:
    def __init__(self):
        pass

    
     # 判定是否为对角矩阵 (容差 1e-10)
    def is_diagonal(self, matrix):
        return abs(matrix[0][1]) < 1e-10 and abs(matrix[1][0]) < 1e-10
        


    def swap_two_gate(self, n,g0,g1):
        "g0在左，g1在右"
        cir_temp = Circuit(n,[]) # 创建一个空的临时线路用于存放结果

     # 规则11. 纯对角门的目标-控制对称性等价 
        if 'p' in g0.name and 'p' in g1.name and self.is_diagonal(g0.para) and self.is_diagonal(g1.para):
            # 提取包含目标位在内的完整触发条件（对角门的目标位等价于条件为1的控制位）
            cond0 = g0.q_c.copy()
            cond0[g0.q_t] = 1
            cond1 = g1.q_c.copy()
            cond1[g1.q_t] = 1
            if cond0 == cond1: # 如果在物理上控制流和目标完全对称
                if np.allclose(np.dot(g1.para, g0.para), np.eye(2)):
                    return cir_temp, True
                else:
                    u = np.dot(g1.para, g0.para)
                    g = Gate(name='p', q_c=g0.q_c, q_t=g0.q_t, para=u)
                    cir_temp.data = [g]
                    return cir_temp, True

    # 规则1. 同位点门的合并与抵消   

        # 控制条件完全相同，且目标比特也完全相同
        if g0.q_c==g1.q_c and g0.q_t==g1.q_t:
            if np.allclose(np.dot(g1.para,g0.para),np.eye(2)):# 如果相乘等于单位矩阵，说明两门刚好互逆可消
                return cir_temp,True
            else: # 如果不互逆，就把它们的矩阵乘起来合并成一个新的门 U
                u = np.dot(g1.para,g0.para)
                g = Gate(name='u',q_c=g0.q_c,q_t=g0.q_t,para=u) 
                cir_temp.data=[g]
                return cir_temp,True
            
        #某处控制条件或目标比特不同:
        com_q_c = [k for k in g0.q_c if k in g1.q_c]  # 找出两个门共同拥有的控制比特集合
        c = [abs(g0.q_c[k]-g1.q_c[k]) for k in com_q_c]   # 对于每个共同控制比特，比较它们的控制条件是否相同，得到一个列表c，其中1表示不同，0表示相同

    ####-----------处理特殊情况

    # 规则2. 双控制条件差异的分解展开
        if 'x' in g0.name and 'x' in g1.name:  
            if sum(c)==2 and set(g0.q_c.keys())==set(g1.q_c.keys()) and g0.q_t==g1.q_t:
                p0 = c.index(1)     
                p1 = p0+1+c[p0+1:].index(1) 

                q_idx_0 = com_q_c[p0]
                q_idx_1 = com_q_c[p1]
                
                # 1. 提取共同的控制条件集合 R
                cond_R = {}
                for k in g0.q_c:
                    if k != q_idx_0 and k != q_idx_1:
                        cond_R[k] = g0.q_c[k]

                # 2. 构造正交降维：分别受控于 (R 且 q_idx_0=1) 和 (R 且 q_idx_1=1)
                cond0 = cond_R.copy()
                cond1 = cond_R.copy()
                cond0[q_idx_0] = 1  
                cond1[q_idx_1] = 1  

                g00 = Gate('x', cond0, g0.q_t, g0.para)
                g11 = Gate('x', cond1, g1.q_t, g1.para) 
                cir_temp.data.append(g00)
                cir_temp.data.append(g11)
                
                # 3. 布尔代数展开的常数项补偿：如果原控制位同向(如11和00)
                if g0.q_c[q_idx_0] == g0.q_c[q_idx_1]:
                    # 关键修复：补偿门必须受控于共同条件 R，绝不能是空集 {} 
                    g = Gate('x', cond_R, g1.q_t, g1.para)
                    cir_temp.data.append(g)
                    
                return cir_temp, True
                    
        Z=np.array([[1,0],[0,-1]])
        if 'p' in g0.name and 'p' in g1.name: 
            if sum(c)==2 and set(g0.q_c.keys())==set(g1.q_c.keys()) and g0.q_t==g1.q_t and np.allclose(g0.para,Z) and np.allclose(g1.para,Z):
                p0 = c.index(1)
                p1 = p0+1+c[p0+1:].index(1)
                
                q_idx_0 = com_q_c[p0]
                q_idx_1 = com_q_c[p1]
                
                cond_R = {}
                for k in g0.q_c:
                    if k != q_idx_0 and k != q_idx_1:
                        cond_R[k] = g0.q_c[k]

                cond0 = cond_R.copy()
                cond1 = cond_R.copy()
                cond0[q_idx_0] = 1
                cond1[q_idx_1] = 1

                g00 = Gate('p', cond0, g0.q_t, g0.para)
                g11 = Gate('p', cond1, g1.q_t, g1.para)
                cir_temp.data.append(g00)
                cir_temp.data.append(g11)
                
                if g0.q_c[q_idx_0] == g0.q_c[q_idx_1]:
                    g = Gate('p', cond_R, g1.q_t, g1.para)
                    cir_temp.data.append(g)
                    
                return cir_temp, True


# 规则3. 特殊对易关系与相位反冲 (Phase Kickback)   
#   # Rule 3A: commuting phase on control (支持 T, S 等任意相位门穿透单/多控位)
        if ('x' in g0.name and 'p' in g1.name
            and self.is_diagonal(g1.para)
            and g1.q_t in g0.q_c):

            # 任意相位门作用于 X 门的控制位上时，绝对对易
            cir_temp.data.extend([g1, g0])
            return cir_temp, True

        if ('x' in g1.name and 'p' in g0.name
            and self.is_diagonal(g0.para)
            and g0.q_t in g1.q_c):

            cir_temp.data.extend([g1, g0])
            return cir_temp, True
        
        # Rule 3B: phase kickback through CNOT
        # CX(c,t), CP(k,t) -> CP(k,t), CP(k,c), CX(c,t)
        if ('x' in g0.name and 'p' in g1.name
            and np.allclose(g1.para, Z)
            and len(g0.q_c) == 1
            and len(g1.q_c) == 1
            and g1.q_t == g0.q_t): 

            c = list(g0.q_c.keys())[0] 
            k = list(g1.q_c.keys())[0]
            t = g0.q_t

            cir_temp.data.append(g1) # 原 CP(k,t)
            g_new = Gate('p', {k: g1.q_c[k]}, c, Z) 
            cir_temp.data.append(g_new) # 新 CP(k,c)
            cir_temp.data.append(g0) # CX

            return cir_temp, True
        
        if ('x' in g1.name and 'p' in g0.name
            and np.allclose(g0.para, Z)
            and len(g1.q_c) == 1
            and len(g0.q_c) == 1
            and g0.q_t == g1.q_t): 

            c = list(g1.q_c.keys())[0] 
            k = list(g0.q_c.keys())[0]
            t = g1.q_t

            cir_temp.data.append(g1)
            g_new = Gate('p', {k: g0.q_c[k]}, c, Z) 
            cir_temp.data.append(g_new)
            cir_temp.data.append(g0)

            return cir_temp, True


    # 规则9: 非门控制位穿透翻转
        # 无控的 X 门可以直接穿透任何多控门的控制位，并翻转对应控制位的触发极性
        if 'x' in g0.name and 'x' in g1.name:
            # X 在左，穿过 g1 的控制位
            if len(g0.q_c) == 0 and g0.q_t in g1.q_c:
                new_g1_cond = g1.q_c.copy()
                new_g1_cond[g0.q_t] = 1 - new_g1_cond[g0.q_t]
                g_new_left = Gate('x', new_g1_cond, g1.q_t, g1.para)
                g_new_right = Gate('x', g0.q_c, g0.q_t, g0.para)
                cir_temp.data = [g_new_left, g_new_right]
                return cir_temp, True
            
            # X 在右，穿过 g0 的控制位
            if len(g1.q_c) == 0 and g1.q_t in g0.q_c:
                new_g0_cond = g0.q_c.copy()
                new_g0_cond[g1.q_t] = 1 - new_g0_cond[g1.q_t]
                g_new_left = Gate('x', g1.q_c, g1.q_t, g1.para)
                g_new_right = Gate('x', new_g0_cond, g0.q_t, g0.para)
                cir_temp.data = [g_new_left, g_new_right]
                return cir_temp, True

    # 规则10: 受控反计算吸收 (2-Gate 共轭穿越形式)
        # 受控门穿透并带翻转的条件是：外层受控门必须完美匹配内层门的剩余条件
        if 'x' in g0.name and 'x' in g1.name:
            # 情况 A: g0 的目标位是 g1 的控制位
            if g0.q_t in g1.q_c:
                g1_cond_without_b = {k: v for k, v in g1.q_c.items() if k != g0.q_t}
                if g0.q_c == g1_cond_without_b and len(g0.q_c) > 0: # len>0 确保属于受控门范畴
                    new_g1_cond = g1.q_c.copy()
                    new_g1_cond[g0.q_t] = 1 - new_g1_cond[g0.q_t] 
                    g_new_left = Gate('x', new_g1_cond, g1.q_t, g1.para)
                    g_new_right = Gate('x', g0.q_c, g0.q_t, g0.para)
                    cir_temp.data = [g_new_left, g_new_right]
                    return cir_temp, True

            # 情况 B: g1 的目标位是 g0 的控制位
            if g1.q_t in g0.q_c:
                g0_cond_without_b = {k: v for k, v in g0.q_c.items() if k != g1.q_t}
                if g1.q_c == g0_cond_without_b and len(g1.q_c) > 0:
                    new_g0_cond = g0.q_c.copy()
                    new_g0_cond[g1.q_t] = 1 - new_g0_cond[g1.q_t]
                    g_new_left = Gate('x', g1.q_c, g1.q_t, g1.para)
                    g_new_right = Gate('x', new_g0_cond, g0.q_t, g0.para)
                    cir_temp.data = [g_new_left, g_new_right]
                    return cir_temp, True

        # if 'x' in g0.name and 'p' in g1.name and np.allclose(g1.para,Z) and len(g0.q_c)==len(g1.q_c)==1 and g1.q_t in g0.q_c: 
        # # X门和P门交错的情况（Phase Kickback 相位反冲/对易关系处理）
        # # 如果左边是X，右边是P(Z门)，都是单控门，且P的目标位恰好是X的控制位
        #     cir_temp.data.append(g1) # 把 g1(P门) 移到前面
        #     g = Gate('p',{},g1.q_t,Z) # 补偿一个额外的无控制P门
        #     cir_temp.data.append(g0) # 再放 g0(X门)
        #     return cir_temp,True
        # if 'x' in g1.name and 'p' in g0.name and np.allclose(g0.para,Z) and len(g0.q_c)==len(g1.q_c)==1 and g0.q_t in g1.q_c:
        #     cir_temp.data.append(g1)
        #     g = Gate('p',{},g0.q_t,Z)
        #     cir_temp.data.append(g0)
        #     return cir_temp,True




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

   # 规则7. 包含控制子集时的基变换 
        # 仅在 g1 为无控门时物理意义才成立，否则会导致受控演化态丢失
        if len(g1.q_c) == 0 and g0.q_t == g1.q_t:
            u = np.dot(g1.para, np.dot(g0.para, g1.para.T.conj()))
            # 新门继承 g0 的控制条件，将 name 改为 'u' 以免参数类型混乱
            g = Gate('u', g0.q_c, g0.q_t, u)
            cir_temp.data = [g1, g]
            return cir_temp, True
        

    # 规则8. H门在相位门控制位上的共轭穿越
        H_mat = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        Z_mat = np.array([[1, 0], [0, -1]])

        def is_h_gate(g):
            # 在你的 Cir 架构中，无控 H 门传入后默认被命名为 'u'
            return 'u' in g.name and len(g.q_c) == 0 and np.allclose(g.para, H_mat)

        def is_z_gate(g):
            # 匹配 CZ 或 MCZ 门
            return 'p' in g.name and np.allclose(g.para, Z_mat)

        # 情况 A: CZ 在左 (g0)，H 在右 (g1)，且 H 作用在 CZ 的控制位上
        if is_z_gate(g0) and is_h_gate(g1) and g1.q_t in g0.q_c:
            new_target = g1.q_t  # 原本的控制位变成了新的 target
            
            # 构造新的控制字典：移除原本的控制位，把原本的 target 加进来当控制位
            new_ctrl = {k: v for k, v in g0.q_c.items() if k != new_target}
            new_ctrl[g0.q_t] = 1 # 默认触发条件为 1
            
            g_new_x = Gate('x', new_ctrl, new_target)
            cir_temp.data = [g1, g_new_x]
            return cir_temp, True

        # 情况 B: H 在左 (g0)，CZ 在右 (g1)，且 H 作用在 CZ 的控制位上
        if is_h_gate(g0) and is_z_gate(g1) and g0.q_t in g1.q_c:
            new_target = g0.q_t
            
            new_ctrl = {k: v for k, v in g1.q_c.items() if k != new_target}
            new_ctrl[g1.q_t] = 1 
            
            g_new_x = Gate('x', new_ctrl, new_target)
            cir_temp.data = [g_new_x, g0]
            return cir_temp, True
        


        
    
        # 无法交换或合并    
        cir_temp.data = [g0, g1]
        return cir_temp, False

    # cc = QuantumCircuit(5)

    # cc.mcp(np.pi,[3],2,ctrl_state = '1')
    # cc.mcp(np.pi,[4,3],2,ctrl_state = '11')
    # print(cc)
    # c,res = swap_two_gate(5,cc.data[0],cc.data[1])
    # print(res)
    # c.draw('mpl')





    def swap_a_gate_to_head(self, cir_l,g):
        n=cir_l.num_qubits 
        cir_new = Circuit(n,[])  # 初始化新线路
        if len(cir_l.data)==0:    # 如果原有线路是空的，直接把门加进去
            cir_new.data.append(g)
            return cir_new,True
        for k in range(len(cir_l.data)-1,-1,-1):     # 从线路的最右边（最后一个门）开始，逆序向左遍历
            cir_t,res = self.swap_two_gate(n,cir_l.data[k],g)    # 让已有线路中的门 cir_l.data[k] 尝试与新门 g 进行交换/合并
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


    def mcu_opt_pass(self, cir):
        n2 = cir.num_qubits
        cir_l = Circuit(n2,[]) 
        for g in cir.data: # 遍历未优化的原始线路中的每一个门
            cir_t,res = self.swap_a_gate_to_head(cir_l,g)  # 像插扑克牌一样，把新抽到的门往已经排好的序列左边尽量插
            cir_l = cir_t  # 更新优化后的线路
        return cir_l
    

if __name__ == "__main__":
    g0 = Gate('mcx',{7:0,6:1,5:1,4:1,3:1,2:1,1:1},0)
    g1 = Gate('mcx',{7:1,6:1,5:1,4:1,3:1,2:1,1:1},0)
    g2 = Gate('mcx',{6:0,5:1,4:1,3:1,2:1,1:1},0)
    cir = Circuit(8,[g0,g1,g2])
    cir_qis = cir.to_qis_cir()
    cir_qis.draw('mpl', filename='0_origin.png')
    c = CircuitOptimizer()
    cir_opt = c.mcu_opt_pass(cir)
    cir_qis2 = cir_opt.to_qis_cir()
    cir_qis2.draw('mpl', filename='0_opt.png')