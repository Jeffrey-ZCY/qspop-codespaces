import unittest
import numpy as np
from qiskit.quantum_info import Operator
from Cir import Gate, Circuit
from cirop import CircuitOptimizer

class TestCircuitOptimizer(unittest.TestCase):
    def setUp(self):
        self.opt = CircuitOptimizer()
        self.I = np.eye(2)
        self.X = np.array([[0, 1], [1, 0]])
        self.Z = np.array([[1, 0], [0, -1]])
        
    def _verify_unitary_equivalence(self, cir_original, cir_optimized):
        """
        核心验证逻辑：将自定义 Circuit 转为 Qiskit Circuit，
        然后提取并对比两个线路的全局酉矩阵。
        """
        qis_orig = cir_original.to_qis_cir()
        qis_opt = cir_optimized.to_qis_cir()
        
        # 补齐比特数，防止出现空线路导致 Operator 无法生成的边界情况
        if qis_orig.num_qubits == 0:
            return
            
        op_orig = Operator(qis_orig).data
        op_opt = Operator(qis_opt).data
        
        # 考虑到全局相位差，使用 np.allclose 对比矩阵
        self.assertTrue(np.allclose(op_orig, op_opt, atol=1e-8), "酉矩阵不等价，线路逻辑被破坏！")

    def test_rule1_cancellation(self):
        """测试规则1：同位点门互逆抵消"""
        # 构造连续两个受控 X 门 (CX)
        g1 = Gate(name='x', q_c={0: 1}, q_t=1)
        g2 = Gate(name='x', q_c={0: 1}, q_t=1)
        cir = Circuit(num_qubits=2, data=[g1, g2])
        
        opt_cir = self.opt.mcu_opt_pass(cir)
        
        # 预期：X^2 = I，门被完全抵消
        self.assertEqual(len(opt_cir.data), 0)
        self._verify_unitary_equivalence(cir, opt_cir)

    def test_rule2_boolean_expansion(self):
        """测试规则2：双控制条件差异的分解展开"""
        # A*B*X 与 !A*!B*X 这种逻辑合并
        g0 = Gate(name='x', q_c={0: 1, 1: 1, 2: 1}, q_t=3)
        g1 = Gate(name='x', q_c={0: 0, 1: 0, 2: 1}, q_t=3)
        cir = Circuit(num_qubits=4, data=[g0, g1])
        
        opt_cir = self.opt.mcu_opt_pass(cir)
        
        self.assertTrue(len(opt_cir.data) >= 1) 
        self._verify_unitary_equivalence(cir, opt_cir)

    def test_rule3_phase_kickback(self):
        """测试规则3：特殊对易关系与相位反冲"""
        # 构造 CX(c, t) 和 CZ(k, t)
        g0 = Gate(name='x', q_c={0: 1}, q_t=2) # CX
        g1 = Gate(name='p', q_c={1: 1}, q_t=2, para=self.Z) # CZ (P门且参数为Z)
        cir = Circuit(num_qubits=3, data=[g0, g1])
        
        opt_cir = self.opt.mcu_opt_pass(cir)
        
        # 验证矩阵等价性
        self._verify_unitary_equivalence(cir, opt_cir)

    def test_rule4_trivial_commutation(self):
        """测试规则4：物理无交集的平凡对易"""
        g0 = Gate(name='x', q_c={0: 1}, q_t=1)
        g1 = Gate(name='p', q_c={2: 1}, q_t=3, para=self.Z)
        cir = Circuit(num_qubits=4, data=[g0, g1])
        
        opt_cir = self.opt.mcu_opt_pass(cir)
        
        # 预期：g1 成功穿过 g0 移动到最前面
        self.assertEqual(opt_cir.data[0].name, 'p')
        self.assertEqual(opt_cir.data[1].name, 'x')
        self._verify_unitary_equivalence(cir, opt_cir)

    def test_rule5_boolean_reduction(self):
        """测试规则5：单一控制条件相反的布尔降维"""
        # (q0=1, q1=1) + (q0=1, q1=0) -> q0=1
        g0 = Gate(name='x', q_c={0: 1, 1: 1}, q_t=2)
        g1 = Gate(name='x', q_c={0: 1, 1: 0}, q_t=2)
        cir = Circuit(num_qubits=3, data=[g0, g1])
        
        opt_cir = self.opt.mcu_opt_pass(cir)
        
        # 预期：降维为一个单控 CX 门
        self.assertEqual(len(opt_cir.data), 1)
        self.assertEqual(opt_cir.data[0].q_c, {0: 1})
        self._verify_unitary_equivalence(cir, opt_cir)


    def setUp(self):
        self.opt = CircuitOptimizer()
        self.I = np.eye(2)
        self.X = np.array([[0, 1], [1, 0]])
        self.Z = np.array([[1, 0], [0, -1]])
        # 给规则7补充一个Hadamard门矩阵
        self.H = np.array([[1, 1], [1, -1]]) / np.sqrt(2) 
        
    # ... (前面的 test_rule1 到 test_rule5 保持不变) ...

    def test_rule6_hermitian_differential(self):
        """测试规则6：厄米门的控制位差分代换"""
        # 构造 CCX(q0=1, q1=1 -> q2) 和 CX(q0=1 -> q2)
        # 两者相遇，等价于生成一个 CX(q0=1, q1=0 -> q2)
        g0 = Gate(name='x', q_c={0: 1, 1: 1}, q_t=2) 
        g1 = Gate(name='x', q_c={0: 1}, q_t=2)       
        cir = Circuit(num_qubits=3, data=[g0, g1])
        
        opt_cir = self.opt.mcu_opt_pass(cir)
        
        # 预期：被合并成了1个门，且控制条件中缺失的那一位被反转（q1变为0）
        self.assertEqual(len(opt_cir.data), 1)
        self.assertEqual(opt_cir.data[0].q_c, {0: 1, 1: 0})
        self._verify_unitary_equivalence(cir, opt_cir)

    def test_rule7_basis_transformation(self):
        """测试规则7：包含控制子集时的基底共轭穿越"""
        # g0 为 CX(0 -> 1)
        g0 = Gate(name='x', q_c={0: 1}, q_t=1) 
        # g1 为 H(1)。名称设为 'u'，确保能被 Cir.py 的 to_qis_cir 正确解析为 UnitaryGate
        g1 = Gate(name='u', q_c={}, q_t=1, para=self.H)
        cir = Circuit(num_qubits=2, data=[g0, g1])
        
        opt_cir = self.opt.mcu_opt_pass(cir)
        
        # 预期1：g1(无控H门) 成功穿过受控门，移动到了前面 (index 0)
        self.assertEqual(opt_cir.data[0].name, 'u')
        self.assertEqual(len(opt_cir.data[0].q_c), 0)
        
        # 预期2：g0 被共轭转换为了新门 (H * X * H = Z)，并被自动降维识别为对角相移门 'p'
        self.assertEqual(opt_cir.data[1].name, 'p')
        self.assertTrue(np.allclose(opt_cir.data[1].para, self.Z), "基底变换矩阵计算错误！")
        
        # 全局酉矩阵等价
        self._verify_unitary_equivalence(cir, opt_cir)

    def test_rule8_phase_control_conjugation(self):
        """测试规则8：H门在相位门控制位上的共轭穿越 (CZ -> 逆向CX)"""
        # 构造 CZ(q0=1 -> q1) 在左，无控 H(q0) 在右
        # 注意：H作用在了CZ的控制位(q0)上
        g0 = Gate(name='p', q_c={0: 1}, q_t=1, para=self.Z) 
        g1 = Gate(name='u', q_c={}, q_t=0, para=self.H)
        cir = Circuit(num_qubits=2, data=[g0, g1])
        
        opt_cir = self.opt.mcu_opt_pass(cir)
        
        # 预期1：g1(H门) 成功穿过，移动到了前面 (index 0)
        self.assertEqual(opt_cir.data[0].name, 'u')
        self.assertEqual(opt_cir.data[0].q_t, 0)
        
        # 预期2：g0(CZ) 被共轭转换为了反向的 CX (原先 target 为1，现在 target 为0)
        self.assertEqual(opt_cir.data[1].name, 'x')
        self.assertEqual(opt_cir.data[1].q_c, {1: 1}) # 控制位变成了 1
        self.assertEqual(opt_cir.data[1].q_t, 0)      # 目标位变成了 0
        
        # 全局酉矩阵等价
        self._verify_unitary_equivalence(cir, opt_cir)

    def test_rule9_x_control_traversal(self):
        """测试规则9：非门控制位穿透与极性翻转"""
        # 构造 X(q0) 在左, CCX(q0=1, q1=1 -> q2) 在右
        g0 = Gate(name='x', q_c={}, q_t=0)
        g1 = Gate(name='x', q_c={0: 1, 1: 1}, q_t=2)
        cir = Circuit(num_qubits=3, data=[g0, g1])
        
        opt_cir = self.opt.mcu_opt_pass(cir)
        
        # 预期：g1 穿透到了左边，且其对 q0 的受控极性被翻转为 0
        self.assertEqual(opt_cir.data[0].name, 'x')
        self.assertEqual(opt_cir.data[0].q_c, {0: 0, 1: 1})
        self.assertEqual(opt_cir.data[0].q_t, 2)
        
        # 预期：g0(无控X门) 移动到了右边
        self.assertEqual(opt_cir.data[1].name, 'x')
        self.assertEqual(len(opt_cir.data[1].q_c), 0)
        self.assertEqual(opt_cir.data[1].q_t, 0)
        
        self._verify_unitary_equivalence(cir, opt_cir)

    def test_rule10_uncomputation_absorption(self):
        """测试规则10：受控反计算吸收"""
        # 构造密码学常见的辅助比特借用结构：
        # CX(0->1) * CCX(0=1, 1=1 -> 2) * CX(0->1)
        g0 = Gate(name='x', q_c={0: 1}, q_t=1)
        g1 = Gate(name='x', q_c={0: 1, 1: 1}, q_t=2)
        g2 = Gate(name='x', q_c={0: 1}, q_t=1)
        cir = Circuit(num_qubits=3, data=[g0, g1, g2])
        
        # 编译器会自动利用冒泡排序将 3 个门压缩
        opt_cir = self.opt.mcu_opt_pass(cir)
        
        # 预期：完全吸收反计算，只剩下 1 个多控门！且被借用的控制位极性翻转为 0
        self.assertEqual(len(opt_cir.data), 1)
        self.assertEqual(opt_cir.data[0].name, 'x')
        self.assertEqual(opt_cir.data[0].q_c, {0: 1, 1: 0})
        self.assertEqual(opt_cir.data[0].q_t, 2)
        
        self._verify_unitary_equivalence(cir, opt_cir)

    def test_rule11_diagonal_symmetry(self):
        """测试规则11：纯对角门的目标-控制对称性等价相消"""
        # 构造代码数据结构不同，但物理本质完全相同的两个 CZ 门
        # g0: 控制位 0，目标位 1
        g0 = Gate(name='p', q_c={0: 1}, q_t=1, para=self.Z)
        # g1: 控制位 1，目标位 0
        g1 = Gate(name='p', q_c={1: 1}, q_t=0, para=self.Z)
        cir = Circuit(num_qubits=2, data=[g0, g1])
        
        opt_cir = self.opt.mcu_opt_pass(cir)
        
        # 预期：优化器成功识别出它们是同一个厄米对角门，连续作用两次相互抵消为空
        self.assertEqual(len(opt_cir.data), 0)
        
        self._verify_unitary_equivalence(cir, opt_cir)

if __name__ == '__main__':
    unittest.main(verbosity=2)