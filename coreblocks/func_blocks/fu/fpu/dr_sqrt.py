from amaranth import *
from transactron import TModule, Method, def_method, Transaction
from transactron.utils import from_method_layout
from coreblocks.func_blocks.fu.fpu.otfc import *
from coreblocks.func_blocks.fu.fpu.otfu import *
from coreblocks.func_blocks.fu.fpu.qsf_tables import *
from coreblocks.func_blocks.fu.fpu.fpu_qsf import *


class DrSqrtParams:
    """Sqrt by digit recurrence parameters

    Parameters
    ----------
    iterations: int
        Number of iterations of digit recurrence
    fractional_bits: int
        width of the fractional part of the float
    result_fractional_bits: int
        Fractional bits of the result we want to compute. The integer bits are always zero before shift
    """

    def __init__(
        self,
        *,
        iterations: int,
        fractional_bits: int,
        result_fractional_bits: int,
    ):
        self.iterations = iterations
        self.fractional_bits = fractional_bits
        self.result_fractional_bits = result_fractional_bits


class DrSqrtMethodLayout:
    """Sqrt by digit recurrence module metohds layouts

    Parameters
    ----------
    dr_sqrt_params: DrSqrtParams
        Parameters of sqrt
    """

    def __init__(self, *, dr_sqrt_params: DrSqrtParams):
        """
        x - operand of sqrt
        result - result of operation
        zero_rem - flag indicating if remainder is zero
        """
        # This algorithm uses fp number with range [1/4;1),
        # so we only get number of fractional bits
        self.sqrt_init_in_layout = [
            ("x", dr_sqrt_params.fractional_bits),
        ]
        self.sqrt_run_out_layout = [
            (
                "result",
                dr_sqrt_params.result_fractional_bits,
            ),
            ("zero_rem", 1),
        ]


class DrSqrtModule(Elaboratable):
    """Module for performing radix 2 SQRT by digit recurrence

    Parameters
    ----------
    sqrt_params: DrSqrtParams
        Params for sqrt

    Attributes
    ----------
    sqrt_init: Method
        Transactional method for initiating sqrt
        Takes 'sqrt_init_in_layout' as argument
    sqrt_run: Method
        Performs sqrt operation
        Returns 'sqrt_run_out_layout' as argument
    """

    def __init__(self, *, sqrt_params: DrSqrtParams):
        self.sqrt_params = sqrt_params
        self.otfc_params = OTFCParams(
            result_width=self.sqrt_params.result_fractional_bits, digit_width=DigitWidth.WIDTH_ONE
        )
        self.otfu_params = OTFUParams(result_width=sqrt_params.fractional_bits + 1)

        self.method_layouts = DrSqrtMethodLayout(dr_sqrt_params=sqrt_params)
        self.sqrt_init = Method(i=self.method_layouts.sqrt_init_in_layout)
        self.sqrt_result = Method(o=self.method_layouts.sqrt_run_out_layout)

    def elaborate(self, platform):
        m = TModule()
        m.submodules.otfc = otfc = OTFCModule(otfc_params=self.otfc_params)
        m.submodules.otfu = otfu = OTFUModule(otfu_params=self.otfu_params)

        # Integer bits needed for residual computation
        integer_bits = 3
        counter_max = self.sqrt_params.iterations

        counter = Signal(range(0, counter_max + 1))
        residual = Signal(signed(integer_bits + self.sqrt_params.fractional_bits))

        residual_negative = Signal()
        residual_is_zero = Signal()
        otfc_response = Signal(from_method_layout(otfc.method_layouts.otfc_result_out_layout))
        otfu_response = Signal(from_method_layout(otfu.method_layouts.otfu_result_out_layout))

        with m.FSM(init="Idle"):
            with m.State("Idle"):

                @def_method(m, self.sqrt_init)
                def _(x):
                    otfc.otfc_reset(m)
                    otfu.otfu_reset(m)
                    m.d.sync += residual.eq(x)
                    m.d.sync += residual_negative.eq(0)
                    m.d.sync += residual_is_zero.eq(0)
                    m.d.sync += counter.eq(0)
                    m.next = "Loop"

            with m.State("Loop"):
                # +1 is to not lost bit due to left shift
                shifted_residual = Signal(self.sqrt_params.fractional_bits + integer_bits + 1)
                new_residual = Signal(signed(self.sqrt_params.fractional_bits + integer_bits))
                res_integer_bits = Signal(signed(integer_bits + 1))

                m.d.comb += shifted_residual.eq(residual << 1)
                m.d.comb += res_integer_bits.eq(shifted_residual[-4:].as_signed())

                qsf_sign = Signal()
                qsf_digit = Signal()

                with Transaction().always_body(m):
                    otfu_response = otfu.otfu_result(m)
                    with m.If(qsf_sign == 0):
                        with m.If(qsf_digit == 1):
                            m.d.comb += new_residual.eq(shifted_residual + otfu_response["f_one"])
                        with m.Else():
                            m.d.comb += new_residual.eq(shifted_residual)
                    with m.Else():
                        m.d.comb += new_residual.eq(shifted_residual + otfu_response["f_m_one"])
                
                with Transaction().always_body(m):
                    m.d.comb += Assert((res_integer_bits >= -5) & (res_integer_bits <= 3))
                    with m.If((0 <= res_integer_bits) & (res_integer_bits <= 3)):
                        m.d.comb += qsf_sign.eq(0)
                        m.d.comb += qsf_digit.eq(1)
                    with m.Elif(res_integer_bits == -1):
                        m.d.comb += qsf_sign.eq(0)
                        m.d.comb += qsf_digit.eq(0)
                    with m.Else():
                        m.d.comb += qsf_sign.eq(1)
                        m.d.comb += qsf_digit.eq(1)
                    otfc.otfc_add_digit(m, sign=qsf_sign, q=qsf_digit)
                    otfu.otfu_add_digit(m, sign=qsf_sign, q=qsf_digit)
                m.d.sync += counter.eq(counter + 1)

                m.d.sync += residual_negative.eq(new_residual.as_signed() < 0)
                m.d.sync += residual_is_zero.eq(new_residual == 0)
                m.d.sync += residual.eq(new_residual)
                next_counter = counter + 1
                with m.If(next_counter == counter_max):
                    m.next = "Result"
            with m.State("Result"):

                @def_method(m, self.sqrt_result)
                def _():
                    zero_rem = Signal()
                    adjusted_result = Signal(self.sqrt_params.result_fractional_bits)
                    aligned_residual = Signal(signed(self.sqrt_params.result_fractional_bits + 3))
                    m.d.sync += counter.eq(0)
                    m.d.av_comb += otfc_response.eq(otfc.otfc_result(m, shift=0))
                    with m.If(residual_negative):
                        m.d.av_comb += adjusted_result.eq((otfc_response["result"] - 1))
                        m.d.av_comb += aligned_residual.eq(residual + (otfc_response["result"] << 1) -1)
                        m.d.av_comb += zero_rem.eq(aligned_residual == 0)
                    with m.Else():
                        m.d.av_comb += zero_rem.eq(residual_is_zero)
                        m.d.av_comb += adjusted_result.eq(otfc_response["result"])
                    m.next = "Idle"
                    m.d.comb += Print("aligned_residual: ", aligned_residual)
                    return {"result": adjusted_result, "zero_rem": zero_rem}
        m.d.sync += Print("counter: ", counter, " residual: ", residual.as_unsigned(), " shifted_residual: ", shifted_residual, "res_integer_bits: ",
        res_integer_bits, " qsf_sign: ", qsf_sign, " qsf_digit: ", qsf_digit, " otfu_resp_f_one: ", otfu_response["f_one"], 
        " otfu_resp_f_m_one: ", otfu_response["f_m_one"], " new_residual: ", new_residual)
        return m
