from amaranth import *
from transactron import TModule, Method, def_method
from transactron.utils.transactron_helpers import from_method_layout
from coreblocks.func_blocks.fu.fpu.fpu_common import (
    FPUParams,
    create_data_input_layout,
    create_output_layout,
    FPUCommonValues,
)


class FPUMinMaxMethodLayout:
    """FPU MinMax module method layout

    Parameters
    ----------
    fpu_params; FPUParams
        FPU parameters
    """

    def __init__(self, *, fpu_params: FPUParams):
        self.minmax_in_layout = [
            ("op_1", create_data_input_layout(fpu_params)),
            ("op_2", create_data_input_layout(fpu_params)),
            ("min", 1),
        ]
        """
        | Input layout for MinMax
        | op_1 - layout containing data of the first operand
        | op_2 - layout containing data of the second operand
        | min - flag indicating whether the operation is minimum or maximum

        | op_1 and op_2 are created using
          :meth:`create_data_input_layout <coreblocks.func_blocks.fu.fpu.fpu_common.create_data_input_layout>`
        """
        self.minmax_out_layout = {
            ("out_sign", 1),
            ("out_exp", fpu_params.exp_width),
            ("out_sig", fpu_params.sig_width),
            ("invalid_operation", 1),
        }


class FPUMinMaxModule(Elaboratable):
    """
    | FPU Min/Max module

    Parameters
    ----------
    fpu_params: FPUParams
        FPU rounding module parameters

    Attributes
    ----------
    minmax_request: Method
        Transactional method for initiating multiplication.
        Takes
        :meth:`minmax_in_layout <coreblocks.func_blocks.fu.fpu.fpu_minmax.FPUMinMaxMethodLayout.minmax_in_layout>`
        as argument.
        Returns result as
        :meth:`minmax_out_layout <coreblocks.func_blocks.fu.fpu.fpu_minmax.FPUMinMaxMethodLayout.minmax_out_layout>`.
    """

    def __init__(self, *, fpu_params: FPUParams):
        self.fpu_params = fpu_params
        self.common_values = FPUCommonValues(self.fpu_params)
        self.method_layouts = FPUMinMaxMethodLayout(fpu_params=self.fpu_params)
        self.minmax_request = Method(
            i=self.method_layouts.minmax_in_layout,
            o=self.method_layouts.minmax_out_layout,
        )

    def elaborate(self, platform):
        m = TModule()

        @def_method(m, self.minmax_request)
        def _(op_1, op_2, min):
            result_sign = Signal()
            result_exp = Signal(self.fpu_params.exp_width)
            result_sig = Signal(self.fpu_params.sig_width)
            invalid_operation = Signal()

            def generate_min_max_asig(condition, true_op, false_op):
                m.d.av_comb += result_sign.eq(Mux(condition, true_op.sign, false_op.sign))
                m.d.av_comb += result_exp.eq(Mux(condition, true_op.exp, false_op.exp))
                m.d.av_comb += result_sig.eq(Mux(condition, true_op.sig, false_op.sig))

            with m.If(op_1.is_nan | op_2.is_nan):
                is_op_1_snan = op_1.is_nan & (op_1.sig & ~op_1.sig[-2])
                is_op_2_snan = op_1.is_nan & (op_2.sig & ~op_2.sig[-2])
                with m.If(is_op_1_snan | is_op_2_snan):
                    m.d.av_comb += result_sign.eq(0)
                    m.d.av_comb += result_exp.eq(self.common_values.max_exp)
                    m.d.av_comb += result_sig.eq(self.common_values.canonical_nan_sig)
                    m.d.av_comb += invalid_operation.eq(1)
                with m.Elif(op_1.is_nan & op_2.is_nan):
                    m.d.av_comb += result_sign.eq(0)
                    m.d.av_comb += result_exp.eq(self.common_values.max_exp)
                    m.d.av_comb += result_sig.eq(self.common_values.canonical_nan_sig)
                with m.Else():
                    generate_min_max_asig(op_1.is_nan, op_2, op_1)
            with m.Elif(min):
                with m.If(op_1.sign != op_2.sign):
                    generate_min_max_asig(op_1.sign, op_1, op_2)
                with m.Elif(op_1.exp != op_2.exp):
                    with m.If(op_1.sign):
                        generate_min_max_asig((op_1.exp < op_2.exp), op_2, op_1)
                    with m.Else():
                        generate_min_max_asig((op_1.exp < op_2.exp), op_1, op_2)
                with m.Else():
                    with m.If(op_1.sign):
                        generate_min_max_asig((op_1.sig < op_2.sig), op_2, op_1)
                    with m.Else():
                        generate_min_max_asig((op_1.sig < op_2.sig), op_1, op_2)
            with m.Else():
                with m.If(op_1.sign != op_2.sign):
                    generate_min_max_asig(op_1.sign, op_2, op_1)
                with m.Elif(op_1.exp != op_2.exp):
                    with m.If(op_1.sign):
                        generate_min_max_asig((op_1.exp < op_2.exp), op_1, op_2)
                    with m.Else():
                        generate_min_max_asig((op_1.exp < op_2.exp), op_2, op_1)
                with m.Else():
                    with m.If(op_1.sign):
                        generate_min_max_asig((op_1.sig < op_2.sig), op_1, op_2)
                    with m.Else():
                        generate_min_max_asig((op_1.sig < op_2.sig), op_2, op_1)
            return {
                "out_sign": result_sign,
                "out_exp": result_exp,
                "out_sig": result_sig,
                "invalid_operation": invalid_operation,
            }

        return m
