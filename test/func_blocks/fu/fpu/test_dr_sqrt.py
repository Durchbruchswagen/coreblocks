from coreblocks.func_blocks.fu.fpu.dr_sqrt import *
from transactron.testing import *
from amaranth import *
from dataclasses import dataclass


@dataclass
class TCase:
    x: int
    result: int
    zero_rem: int


class TestDR(TestCaseWithSimulator):
    def test_manual(self):
        params = DrSqrtParams(
            iterations=8,
            fractional_bits=8,
            result_fractional_bits=8,
        )
        sqrt = SimpleTestCircuit(DrSqrtModule(sqrt_params=params))

        async def tests(sim: TestbenchContext):
            input_dict = {}
            test_cases = [
                # sqrt(0.25) = 0.5 - This is one for floats, due to the fact that float are in [1,2) range
                # and Sqrt requires range [1/4, 1)
                TCase(0b01000000, 0b10000000, 1),
                TCase(0b01010000, 0b10001111, 0),
                TCase(0b01100000, 0b10011100, 0),
            ]
            for tc in test_cases:
                print(tc)
                input_dict["x"] = tc.x
                await sqrt.sqrt_init.call(sim, input_dict)
                resp = await sqrt.sqrt_result.call(sim)
                assert resp["result"] == tc.result
                assert resp["zero_rem"] == tc.zero_rem

        async def test_process(sim: TestbenchContext):
            await tests(sim)

        with self.run_simulation(sqrt) as sim:
            sim.add_testbench(test_process)
