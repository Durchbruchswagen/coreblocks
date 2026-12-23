from coreblocks.func_blocks.fu.fpu.fpu_minmax import *
from coreblocks.func_blocks.fu.fpu.fpu_common import FPUParams, FPUClasses, IEEE754_F32
from test.func_blocks.fu.fpu.float_generator import FloatGenerator
from test.func_blocks.fu.fpu.fpu_test_common import FloatConverter, FloatData
from transactron.testing import *
from amaranth import *
from dataclasses import dataclass

gen = FloatGenerator(IEEE754_F32)

neg = 1
pos = 0
min = 1
max = 0


@dataclass
class TCase:
    op_1: dict[str, int]
    op_2: dict[str, int]
    min: int
    result: dict[str, int]
    invalid_operation: int


test_cases = [
    TCase(gen.inf(neg), gen.inf(pos), min, gen.inf(neg), 0),
    TCase(gen.inf(neg), gen.inf(pos), max, gen.inf(pos), 0),
    TCase(gen.max_normal(pos), gen.inf(pos), max, gen.inf(pos), 0),
    TCase(gen.max_normal(pos), gen.inf(pos), min, gen.max_normal(pos), 0),
    TCase(gen.qnan(pos, 1), gen.qnan(pos, 2), max, gen.canonical_nan(), 0),
    TCase(gen.qnan(pos, 1), gen.qnan(pos, 2), min, gen.canonical_nan(), 0),
    TCase(gen.qnan(pos, 1), gen.max_normal(neg), min, gen.max_normal(neg), 0),
    TCase(gen.qnan(pos, 1), gen.max_normal(neg), max, gen.max_normal(neg), 0),
    TCase(gen.snan(pos, 1), gen.max_normal(neg), min, gen.canonical_nan(), 1),
    TCase(gen.snan(pos, 1), gen.max_normal(neg), max, gen.canonical_nan(), 1),
    TCase(gen.snan(pos, 1), gen.qnan(pos, 2), min, gen.canonical_nan(), 1),
    TCase(gen.snan(pos, 1), gen.qnan(pos, 2), max, gen.canonical_nan(), 1),
    TCase(gen.zero(neg), gen.zero(pos), min, gen.zero(neg), 0),
    TCase(gen.zero(neg), gen.zero(pos), max, gen.zero(pos), 0),
    TCase(gen.zero(neg), gen.min_subnormal(pos), min, gen.zero(neg), 0),
    TCase(gen.zero(neg), gen.min_subnormal(pos), max, gen.min_subnormal(pos), 0),
    TCase(gen.zero(neg), gen.min_subnormal(neg), min, gen.min_subnormal(neg), 0),
    TCase(gen.zero(neg), gen.min_subnormal(neg), max, gen.zero(neg), 0),
    TCase(gen.max_normal(pos), gen.min_normal(pos), min, gen.min_normal(pos), 0),
    TCase(gen.max_normal(pos), gen.min_normal(pos), max, gen.max_normal(pos), 0),
    TCase(gen.max_normal(neg), gen.min_normal(pos), min, gen.max_normal(neg), 0),
    TCase(gen.max_normal(neg), gen.min_normal(pos), max, gen.min_normal(pos), 0),
    TCase(gen.min_subnormal(pos), gen.max_normal(pos), min, gen.min_subnormal(pos), 0),
    TCase(gen.min_subnormal(pos), gen.max_normal(pos), max, gen.max_normal(pos), 0),
    TCase(gen.min_subnormal(pos), gen.max_normal(neg), min, gen.max_normal(neg), 0),
    TCase(gen.min_subnormal(pos), gen.max_normal(neg), max, gen.min_subnormal(pos), 0),
    TCase(gen.min_subnormal(pos), gen.max_subnormal(pos), min, gen.min_subnormal(pos), 0),
    TCase(gen.min_subnormal(pos), gen.max_subnormal(pos), max, gen.max_subnormal(pos), 0),
    TCase(gen.min_subnormal(pos), gen.max_subnormal(neg), min, gen.max_subnormal(neg), 0),
    TCase(gen.min_subnormal(pos), gen.max_subnormal(neg), max, gen.min_subnormal(pos), 0),
    TCase(gen.min_subnormal(pos), gen.min_subnormal(pos), min, gen.min_subnormal(pos), 0),
    TCase(gen.min_subnormal(pos), gen.min_subnormal(pos), max, gen.min_subnormal(pos), 0),
]


class TestComp(TestCaseWithSimulator):

    def test_manual(self):
        params = FPUParams(sig_width=24, exp_width=8)
        converter = FloatConverter(params=params)
        minmax = SimpleTestCircuit(FPUMinMaxModule(fpu_params=params))

        async def class_test(sim: TestbenchContext):
            input_dict = {"op_1": {}, "op_2": {}, "min": {}}
            for test_case in test_cases:
                input_dict["op_1"] = converter.to_input_data(test_case.op_1)
                input_dict["op_2"] = converter.to_input_data(test_case.op_2)
                input_dict["min"] = test_case.min
                print(test_case)
                resp = await minmax.minmax_request.call(sim, input_dict)
                exp_result = converter.to_input_data(test_case.result)
                assert resp["out_sign"] == exp_result["sign"]
                assert resp["out_exp"] == exp_result["exp"]
                assert resp["out_sig"] == exp_result["sig"]
                assert resp["invalid_operation"] == test_case.invalid_operation

        async def test_process(sim: TestbenchContext):
            await class_test(sim)

        with self.run_simulation(minmax) as sim:
            sim.add_testbench(test_process)
