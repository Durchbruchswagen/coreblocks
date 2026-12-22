from amaranth import *
from transactron import TModule, Method, def_method, Transaction
from transactron.utils.transactron_helpers import from_method_layout
from coreblocks.func_blocks.fu.fpu.fpu_common import (
    RoundingModes,
    FPUParams,
    create_data_input_layout,
    create_output_layout,
    FPUCommonValues,
)
from coreblocks.func_blocks.fu.fpu.fpu_error_module import FPUErrorModule
from coreblocks.func_blocks.fu.fpu.fpu_rounding_module import FPURounding
from coreblocks.func_blocks.fu.fpu.dr_sqrt import DrSqrtParams, DrSqrtModule
from transactron.utils.amaranth_ext import count_leading_zeros


class FPUSqrtMethodLayout:
    """FPU sqrt module method layout
    v

        Parameters
        ----------
        fpu_params; FPUParams
            FPU parameters
    """

    def __init__(self, *, fpu_params: FPUParams):
        self.sqrt_in_layout = [
            ("op", create_data_input_layout(fpu_params)),
            ("rounding_mode", RoundingModes),
        ]
        """
        | Input layout for multiplication
        | op - layout containing data of theoperand
        | rounding_mode - selected rounding mode
        | op is created using
          :meth:`create_data_input_layout <coreblocks.func_blocks.fu.fpu.fpu_common.create_data_input_layout>`
        """
        self.sqrt_out_layout = create_output_layout(fpu_params)
        """
        Output layout for sqrt. Created using
        :meth:`create_output_layout <coreblocks.func_blocks.fu.fpu.fpu_common.create_output_layout>`
        """


class FPUSqrtModule(Elaboratable):
    """
    | FPU division top module
    | The floating point division consists of two parts:
    | 1. Exponent calcuation - turning both exponents from biased form into un-biased form
    | and then subtracting them together and turing result back into biased form
    | 2. Significand multiplication - Fixed point divison. Important part is that
    | for SRT the operands the divisor need to be in range 1/2 <= d < 1.
    | We deal with with subnormal number by extending exponents range and turning subnormal
    | numbers into normalised numbers.

    Parameters
    ----------
    fpu_params: FPUParams
        FPU rounding module parameters

    Attributes
    ----------
    sqrt_request: Method
        Transactional method for initiating division.
        Takes
        :meth:`sqrt_in_layout <coreblocks.func_blocks.fu.fpu.fpu_div.FPUSqrtMethodLayout.sqrt_in_layout>`
        as argument.
    sqrt_response: Method
        Transactional method for returning result of division.
        Returns result as
        :meth:`sqrt_out_layout <coreblocks.func_blocks.fu.fpu.fpu_div.FPUSqrtMethodLayout.sqrt_out_layout>`.
    """

    def __init__(self, *, fpu_params: FPUParams):
        self.fpu_params = fpu_params
        self.method_layouts = FPUSqrtMethodLayout(fpu_params=self.fpu_params)
        self.common_values = FPUCommonValues(self.fpu_params)
        self.sqrt_request = Method(
            i=self.method_layouts.sqrt_in_layout,
        )
        self.sqrt_result = Method(o=self.method_layouts.sqrt_out_layout)

        self.max_right_shift = 2
        self.additional_bits = 2
        self.dr_div_result_length = self.fpu_params.sig_width + self.max_right_shift + self.additional_bits
        self.sqrt_params = DrSqrtParams(
            iterations=self.dr_div_result_length - 1,
            fractional_bits=self.dr_div_result_length - 1,
            result_fractional_bits=self.dr_div_result_length - 1,
        )

    def elaborate(self, platform):
        m = TModule()

        m.submodules.rounding_module = rounding_module = FPURounding(fpu_params=self.fpu_params)
        m.submodules.exception_module = exception_module = FPUErrorModule(fpu_params=self.fpu_params)
        m.submodules.srt_sqrt = srt_sqrt = DrSqrtModule(sqrt_params=self.sqrt_params)

        rounding_response = Signal(from_method_layout(rounding_module.method_layouts.rounding_out_layout))
        exception_response = Signal(from_method_layout(exception_module.method_layouts.error_out_layout))

        bias = self.common_values.bias
        min_real_exp = Const(1 - bias)
        max_real_exp = Const(self.common_values.max_exp - bias)
        pre_op_norm_exp_min = 2 * min_real_exp.value
        pre_op_norm_exp_max = 2 * max_real_exp.value + 2

        saved_op = Signal(from_method_layout(create_data_input_layout(self.fpu_params)))
        saved_rm = Signal(RoundingModes)
        pre_op_norm_exp = Signal(range(pre_op_norm_exp_min, pre_op_norm_exp_max + 1))
        comb_pre_op_norm_exp = Signal(range(pre_op_norm_exp_min, pre_op_norm_exp_max + 1))
        comb_op_norm_shift = Signal(range(0, self.fpu_params.sig_width + 1))
        op_norm_shift = Signal(range(0, self.fpu_params.sig_width + 1))
        final_sign = Signal()
        exp_odd = Signal()
        srt_response = Signal(from_method_layout(srt_sqrt.method_layouts.sqrt_run_out_layout))

        with m.FSM(init="IDLE"):
            with m.State("IDLE"):

                @def_method(m, self.sqrt_request)
                def _(op, rounding_mode):
                    m.d.sync += saved_op.eq(op)
                    m.d.sync += saved_rm.eq(rounding_mode)
                    m.d.sync += final_sign.eq(op.sign)
                    op_subn = ~op.sig[-1]

                    m.d.av_comb += comb_op_norm_shift.eq(count_leading_zeros(op.sig))
                    m.d.sync += op_norm_shift.eq(comb_op_norm_shift)
                    m.d.comb += comb_pre_op_norm_exp.eq(op.exp - bias + op_subn - comb_op_norm_shift)
                    exp_lsb = comb_pre_op_norm_exp[0]
                    m.d.sync += exp_odd.eq(exp_lsb)
                    m.d.sync += pre_op_norm_exp.eq(comb_pre_op_norm_exp)

                    norm_op_sig = Signal(self.fpu_params.sig_width)

                    m.d.av_comb += norm_op_sig.eq(op.sig << count_leading_zeros(op.sig))

                    extended_sqrt_sig = Signal(self.fpu_params.sig_width + self.max_right_shift + self.additional_bits)
                    m.d.av_comb += extended_sqrt_sig.eq(norm_op_sig << (self.max_right_shift + self.additional_bits))
                    with m.If(exp_lsb):
                        # We want to compute X = Sqrt(2) * Sqrt(S) * 2^k. Assume that exponent is equal
                        # 2^(2*k - 1)
                        with Transaction().body(m):
                            # We want to compute X = Sqrt(2)/2 * 2^k. Assume that exponent is equal
                            # 2^(2k)
                            srt_sqrt.sqrt_init(m, x=(extended_sqrt_sig >> 1))
                            m.next = "WAIT"
                    with m.Else():
                        with Transaction().body(m):
                            srt_sqrt.sqrt_init(m, x=(extended_sqrt_sig >> 2))
                            m.next = "WAIT"

            with m.State("WAIT"):
                with Transaction().body(m):
                    m.d.sync += srt_response.eq(srt_sqrt.sqrt_result(m))
                    m.next = "FINISH"
            with m.State("FINISH"):
                result = Signal(self.fpu_params.sig_width)
                round_bit = Signal()
                sticky_bit_parts = Signal(self.additional_bits + self.max_right_shift - 1)

                # In both cases we need one shift left to normalize result
                m.d.av_comb += Cat(sticky_bit_parts, Cat(round_bit, result)).eq(srt_response["result"] << 1)
                # m.d.av_comb += Print(Format("quotient: {:024b}", quotient))
                # m.d.av_comb += Print(Format("SRT: {:028b}", srt_response["result"]))
                # m.d.av_comb += Print(Format("zero_rem: {}", srt_response["zero_rem"]))
                # m.d.av_comb += Print(Format("SRT[2]: {}", srt_response["result"][-2]))
                post_sqrt_exp_min = pre_op_norm_exp_min - (self.fpu_params.sig_width)
                post_sqrt_exp_max = pre_op_norm_exp_max + 1
                post_sqrt_exp = Signal(range(post_sqrt_exp_min, post_sqrt_exp_max + 1))
                # divive exponent by 2
                m.d.av_comb += post_sqrt_exp.eq(pre_op_norm_exp >> 1)

                sqrt_exp = Signal(self.fpu_params.exp_width)
                sqrt_sig = Signal(self.fpu_params.sig_width)
                round_bit_rm = Signal()
                sticky_bit_rm = Signal()
                with m.If(post_sqrt_exp >= min_real_exp):
                    m.d.av_comb += sqrt_exp.eq(
                        Mux(
                            post_sqrt_exp >= max_real_exp,
                            self.common_values.max_exp,
                            post_sqrt_exp + bias,
                        )
                    )
                    m.d.av_comb += sqrt_sig.eq(result)
                    m.d.av_comb += round_bit_rm.eq(round_bit)
                    m.d.av_comb += sticky_bit_rm.eq(sticky_bit_parts.any() | ~srt_response["zero_rem"])
                with m.Elif(post_sqrt_exp < min_real_exp):
                    # In this case value always will be subnormal
                    m.d.av_comb += sqrt_exp.eq(0)
                    shift_needed = Signal(unsigned(self.fpu_params.exp_width))
                    shift = min_real_exp - post_sqrt_exp
                    width_of_sig = self.fpu_params.sig_width + 1
                    m.d.av_comb += shift_needed.eq(Mux(shift > width_of_sig, width_of_sig, shift))
                    reconstruced_sig = Signal(width_of_sig * 2)
                    m.d.av_comb += reconstruced_sig.eq(Cat(round_bit, result) << width_of_sig)
                    extended_shifted_sig = Signal(width_of_sig * 2)
                    m.d.av_comb += extended_shifted_sig.eq(reconstruced_sig >> shift_needed)
                    shifted_out_bits = Signal(width_of_sig)
                    m.d.av_comb += Cat(shifted_out_bits, Cat(round_bit_rm, sqrt_sig)).eq(extended_shifted_sig)
                    m.d.av_comb += sticky_bit_rm.eq(
                        shifted_out_bits.any() | sticky_bit_parts.any() | ~srt_response["zero_rem"]
                    )

                with Transaction().body(m):
                    resp = rounding_module.rounding_request(
                        m,
                        sign=final_sign,
                        sig=sqrt_sig,
                        exp=sqrt_exp,
                        round_bit=round_bit_rm,
                        sticky_bit=sticky_bit_rm,
                        rounding_mode=saved_rm,
                    )
                    m.d.av_comb += rounding_response.eq(resp)

                is_inf = Signal()
                m.d.av_comb += is_inf.eq(saved_op.is_inf)
                bad_inf = Signal()
                m.d.av_comb += bad_inf.eq(saved_op.is_inf & final_sign)
                is_zero = Signal()
                m.d.av_comb += is_zero.eq(saved_op.is_zero)
                is_nan = Signal()
                m.d.av_comb += is_nan.eq(saved_op.is_nan | bad_inf | (final_sign & ~is_zero))

                exc_sig = Signal(self.fpu_params.sig_width)
                exc_exp = Signal(self.fpu_params.exp_width)
                exc_sign = Signal()
                inexact = Signal()
                invalid_operation = Signal()

                with m.If(is_nan | is_inf | is_zero):
                    m.d.av_comb += inexact.eq(0)
                    with m.If(is_nan):
                        is_any_snan = ~saved_op.sig[-2] & saved_op.is_nan
                        m.d.av_comb += exc_sign.eq(0)
                        m.d.av_comb += exc_exp.eq(self.common_values.max_exp)
                        m.d.av_comb += exc_sig.eq(self.common_values.canonical_nan_sig)
                        m.d.av_comb += invalid_operation.eq(is_any_snan | bad_inf | (final_sign & ~is_zero & ~saved_op.is_nan))
                    with m.Elif(is_inf & ~(bad_inf)):
                        m.d.av_comb += exc_sign.eq(final_sign)
                        m.d.av_comb += exc_exp.eq(saved_op.exp)
                        m.d.av_comb += exc_sig.eq(saved_op.sig)
                    with m.Elif(is_zero):
                        m.d.av_comb += exc_sign.eq(final_sign)
                        m.d.av_comb += exc_exp.eq(0)
                        m.d.av_comb += exc_sig.eq(0)
                with m.Else():
                    m.d.av_comb += exc_sign.eq(final_sign)
                    m.d.av_comb += exc_exp.eq(rounding_response["exp"])
                    m.d.av_comb += inexact.eq(rounding_response["inexact"])
                    with m.If(rounding_response["exp"] == self.common_values.max_exp):
                        m.d.av_comb += exc_sig.eq(2 ** (self.fpu_params.sig_width - 1))
                    with m.Else():
                        m.d.av_comb += exc_sig.eq(rounding_response["sig"])

                with Transaction().body(m):
                    resp = exception_module.error_checking_request(
                        m,
                        sign=exc_sign,
                        sig=exc_sig,
                        exp=exc_exp,
                        rounding_mode=saved_rm,
                        inexact=inexact,
                        invalid_operation=invalid_operation,
                        division_by_zero = 0,
                        input_inf=is_inf,
                    )
                    m.d.sync += exception_response.eq(resp)
                    m.next = "RESULT"

            with m.State("RESULT"):

                @def_method(m, self.sqrt_result)
                def _():
                    m.next = "IDLE"
                    return exception_response

        return m
