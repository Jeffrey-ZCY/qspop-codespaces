import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
import itertools
import copy

to_test = False

class Gate:
    def __init__(self,name='',q_c=None,q_t=0,para=np.eye(2)):
        self.name = name
        if q_c is None:
            self.q_c = {}
        else:
            self.q_c = copy.deepcopy(q_c)
        self.q_t = q_t
        self.nodes = {}
        X = np.array([[0,1],[1,0]])
        if 'x' in name:
            self.para = X
        elif 'p' in name:
            if type(para) == float:
                self.para = np.array([[1,0],[0,np.exp(1j*para)]])
            else:
                self.para = para
        else:
            self.para=para

        if 'u' in name:
            if np.allclose(para,X):
                self.name = 'x'
                self.para = X
            elif abs(para[0][1])<1e-10 and abs(para[1][0])<1e-10:
                self.name = 'p'
        if np.allclose(self.para,np.eye(2)):
            self.name = 'p'
            self.q_c={}
            self.q_t = 0

        if self.q_t in self.q_c:
            self.q_c.pop(self.q_t, None)    
        
        
    def qubits(self):
        return list(self.q_c.keys())+[self.q_t]
            
    def __eq__(self,other):
        return self.q_c==other.q_c and self.q_t == other.q_t and np.allclose(self.para,other.para)
        
    def __str__(self):
        dict_str = '('+", ".join([f"{key}: {value}" for key, value in self.q_c.items()])+')'
        return str((self.name,dict_str,self.q_t,self.para))
        
    def to_qis_cir(self,n):
        cir = QuantumCircuit(n)
        if 'p' in self.name:
            theta = np.angle(self.para[1][1])
            cir.p(theta,self.q_t)
        elif 'x' in self.name:
            cir.x(self.q_t)
        elif 'u' in self.name:
            u3 = UnitaryGate(self.para)
            cir.append(u3,[self.q_t])
        if len(self.q_c)>0:
            cir_new = QuantumCircuit(n)
            sorted_q_c = dict(sorted(self.q_c.items(), reverse=True))
            ctrl_cond = ''
            new_qubits = []
            for k in sorted_q_c:
                ctrl_cond+=str(sorted_q_c[k]) 
                new_qubits.append(k)
            new_qubits.append(self.q_t)
            # print(ctrl_cond,new_qubits)
            for instruction in cir.data:
                g = instruction.operation # 使用属性调用替代元组解包
                cg = g.control(len(self.q_c),ctrl_state=''.join(reversed(ctrl_cond)),annotated=True)
                cir_new.append(cg,new_qubits)
                return cir_new
        return cir

class Circuit:
    def __init__(self,num_qubits=1,data=[]):
        self.num_qubits = num_qubits
        self.data = data if data is not None else []
    def __str__(self):
        s = '['
        for g in self.data:
            s+=str(g)
            s+=','
        s+=']'
        return s      
    def to_qis_cir(self):
        cir = QuantumCircuit(self.num_qubits)
        for g in self.data:
            cir=cir&g.to_qis_cir(self.num_qubits)
        return cir

