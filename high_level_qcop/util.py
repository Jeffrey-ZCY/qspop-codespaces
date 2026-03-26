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


class TDDExtractor:
    def __init__(self, to_test=False):
        self.to_test = to_test

    def eliminate_border_control_x(self, tdd):
        if self.to_test:
            print('border')
        if tdd.node.key == -1:
            return Circuit(0, [])

        n = tdd.node.key + 1
        cir = Circuit(n, [])
        u = tdd.node
        the_map = u.out_maps[1]
        
        while the_map.level > -1:
            q1 = u.key
            q = the_map.level
            if the_map.x == 1:
                cir.data.append(Gate('x', {q1:1}, q))
            the_map = the_map.father

        bran_tdd = get_branch_dd(u, 0)
        # 增加 self. 处理递归调用
        cir_end_t0 = self.eliminate_border_control_x(bran_tdd)

        if tdd.node.successor[0] != tdd.node.successor[1]:
            bran_tdd = get_branch_dd(u, 1)
            cir_end_t1 = self.eliminate_border_control_x(bran_tdd)  # 【改动】
            cir_end_t0 = get_controlled_circuit2(cir_end_t0, {u.key:0}, 1)
            cir_end_t1 = get_controlled_circuit2(cir_end_t1, {u.key:1}, 1)
            cir.data += cir_end_t0.data
            cir.data += cir_end_t1.data
        else:
            cir.data += cir_end_t0.data
        return cir

    def eliminate_border_control_p(self, tdd):
        if self.to_test:
            print('border')
        if tdd.node.key == -1:
            return Circuit(0, [])

        n = tdd.node.key + 1
        cir = Circuit(n, [])
        u = tdd.node
        the_map = u.out_maps[1]
        
        while the_map.level > -1:
            q1 = u.key
            q = the_map.level
            if the_map.rotate > 0:
                cir.data.append(Gate('p', {q1:1}, q, np.pi/4*(8-the_map.rotate)))
            the_map = the_map.father

        bran_tdd = get_branch_dd(u, 0)
        cir_end_t0 = self.eliminate_border_control_p(bran_tdd) # 【改动】

        if tdd.node.successor[0] != tdd.node.successor[1]:
            bran_tdd = get_branch_dd(u, 1)
            cir_end_t1 = self.eliminate_border_control_p(bran_tdd) # 【改动】
            cir_end_t0 = get_controlled_circuit2(cir_end_t0, {u.key:0}, 1)
            cir_end_t1 = get_controlled_circuit2(cir_end_t1, {u.key:1}, 1)
            cir.data += cir_end_t0.data
            cir.data += cir_end_t1.data
        else:
            cir.data += cir_end_t0.data
        return cir

    def eliminate_weight(self, tdd):
        if self.to_test:
            print('weight')
        if tdd.node.key == -1:
            return Circuit(0, []), 1

        n = tdd.node.key + 1
        cir = Circuit(n, [])
        u = tdd.node
        bran_tdd = get_branch_dd(u, 0)
        cir_end_t0, hold_prob0 = self.eliminate_weight(bran_tdd) # 【改动】

        if tdd.node.successor[0] != tdd.node.successor[1]:
            bran_tdd = get_branch_dd(u, 1)
            cir_end_t1, hold_prob1 = self.eliminate_weight(bran_tdd) # 【改动】
            cir_end_t0 = get_controlled_circuit2(cir_end_t0, {u.key:0}, 1)
            cir_end_t1 = get_controlled_circuit2(cir_end_t1, {u.key:1}, 1)
            cir.data += cir_end_t0.data
            cir.data += cir_end_t1.data
        else:
            cir.data += cir_end_t0.data
            hold_prob1 = hold_prob0

        w0 = u.out_weight[0] * hold_prob0
        w1 = u.out_weight[1] * hold_prob1
        a = w1 / w0
        if a != 0:
            if a == 1:
                M = 1/np.sqrt(1+abs(a)**2) * np.array([[1,1],[1,-1]])
            else:
                M = 1/np.sqrt(1+abs(a)**2) * np.array([[1,np.conj(a)],[-a,1]])
            cir.data.append(Gate('u', {}, u.key, M))
            
        hold_prob = w0 * np.sqrt(1+abs(a)**2)
        return cir, hold_prob