from coreblocks.func_blocks.fu.fpu.fpu_sqrt import *
from coreblocks.func_blocks.fu.fpu.fpu_common import IEEE754_F32
from test.func_blocks.fu.fpu.fpu_test_common import (
    SF_F32,
    FPUTester,
    SoftFloatReference,
)
from transactron.testing import *
from test.func_blocks.fu.fpu.mul_test_cases import *
from amaranth import *
import random


class TestDiv(TestCaseWithSimulator):
    def test_manual(self):
        params = IEEE754_F32
        tester = FPUTester(params)
        converter = tester.converter
        m = SimpleTestCircuit(FPUSqrtModule(fpu_params=params))
        sfr = SoftFloatReference()

        async def python_float_test(sim: TestbenchContext, request_adapter: TestbenchIO, result_adapter: TestbenchIO):
            test_runs = 2000
            seed = 42
            random.seed(seed)

            for rm in RoundingModes:
                num = 0
                for i in range(test_runs):
                    float_raw = random.getrandbits(32)
                    (expected_raw, expected_errors) = sfr.sqrt(SF_F32, float_raw, rm)
                    expected = converter.to_output_data(expected_raw, expected_errors)

                    input_dict = {
                        "op": converter.to_input_data(float_raw),
                        "rounding_mode": rm,
                    }
                    print(f"case: {num}, input_dict: {input_dict}, rm: {rm}")
                    await request_adapter.call(sim, input_dict)
                    resp = await result_adapter.call(sim)
                    FPUTester.compare_results(resp, expected)
                    num +=1

        async def test_process(sim: TestbenchContext):
            await python_float_test(sim, m.sqrt_request, m.sqrt_result)
            assert 1 == 2
            await tester.run_test_set(
                rna_cases_mul,
                rna_cases_mul_resp,
                {"rounding_mode": RoundingModes.ROUND_NEAREST_AWAY},
                sim,
                m.mul_request,
            )
            await tester.run_test_set(
                rne_cases_mul,
                rne_cases_mul_resp,
                {"rounding_mode": RoundingModes.ROUND_NEAREST_EVEN},
                sim,
                m.mul_request,
            )
            await tester.run_test_set(
                rpi_cases_mul,
                rpi_cases_mul_resp,
                {"rounding_mode": RoundingModes.ROUND_UP},
                sim,
                m.mul_request,
            )
            await tester.run_test_set(
                rni_cases_mul,
                rni_cases_mul_resp,
                {"rounding_mode": RoundingModes.ROUND_DOWN},
                sim,
                m.mul_request,
            )
            await tester.run_test_set(
                rz_cases_mul,
                rz_cases_mul_resp,
                {"rounding_mode": RoundingModes.ROUND_ZERO},
                sim,
                m.mul_request,
            )
            await tester.run_test_set(
                edge_cases_mul,
                edge_cases_mul_resp,
                {"rounding_mode": RoundingModes.ROUND_NEAREST_AWAY},
                sim,
                m.mul_request,
            )

        # Timeout around test 554, had to increase max_cycles
        with self.run_simulation(m, max_cycles=1000000) as sim:
            sim.add_testbench(test_process)
