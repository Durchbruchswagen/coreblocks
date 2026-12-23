from coreblocks.func_blocks.fu.fpu.fpu_class import *
from coreblocks.func_blocks.fu.fpu.fpu_common import FPUParams, FPUClasses
from test.func_blocks.fu.fpu.fpu_test_common import FloatConverter
from transactron.testing import *
from amaranth import *
from dataclasses import dataclass


@dataclass
class TCase:
    op_1: dict[str, int]
    op_2: dict[str, int]
    min: int
    result: dict[str, int]


test_cases = [
    # Case 1 -inf
    TCase(tv.inf, tv.neg_sign, FPUClasses.NEG_INF),

]


class TestComp(TestCaseWithSimulator):

    def test_manual(self):
        params = FPUParams(sig_width=24, exp_width=8)
        cl = SimpleTestCircuit(FPUClassModule(fpu_params=params))

        async def class_test(sim: TestbenchContext):
            input_dict = {"op": {}}
            for test_case in test_cases:
                input_dict["op"] = test_case.op
                input_dict["op"]["sign"] = test_case.op_sign
                resp = await cl.class_request.call(sim, input_dict)
                exp_result = test_case.result
                assert resp["result"] == exp_result
                assert resp["errors"] == 0

        async def test_process(sim: TestbenchContext):
            await class_test(sim)

        with self.run_simulation(cl) as sim:
            sim.add_testbench(test_process)
