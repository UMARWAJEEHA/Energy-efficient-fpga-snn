// lif_core.sv
// Combinational fixed-point Leaky Integrate-and-Fire update.
// Bit-exact with python/snnfx/fixed.py:lif_step().
//
//   v_leak = LEAK_MODE==0 ? (v_in * DECAY_Q) >>> DB      // multiply leak
//                         : v_in - (v_in >>> SHIFT_K)    // multiplier-free leak
//   v_int  = sat_W(v_leak + i_in)
//   spike  = v_int >= THRESH_Q
//   v_out  = spike ? (RESET_MODE==0 ? 0 : v_int - THRESH_Q) : v_int
//
// All values are signed two's complement with F fractional bits.
// F is not used in the arithmetic; it is documentation for the number format.

module lif_core #(
    parameter int W          = 16,   // membrane width
    parameter int AW         = 16,   // input current width
    parameter int F          = 8,    // fractional bits (format only)
    parameter int LEAK_MODE  = 0,    // 0 = multiply, 1 = shift
    parameter int DB         = 8,    // decay fraction bits (multiply mode)
    parameter int DECAY_Q    = 230,  // beta = DECAY_Q / 2**DB
    parameter int SHIFT_K    = 3,    // shift mode: beta = 1 - 2**-SHIFT_K
    parameter int THRESH_Q   = 256,  // threshold, fixed point
    parameter int RESET_MODE = 0     // 0 = zero, 1 = subtract
) (
    input  logic signed [W-1:0]  v_in,
    input  logic signed [AW-1:0] i_in,
    output logic signed [W-1:0]  v_out,
    output logic                 spike
);
    localparam int PW = W + DB + 1;                // product width
    localparam int SW = ((AW > W) ? AW : W) + 1;   // sum width, never overflows

    localparam logic signed [SW-1:0] VMAX = (SW'(1) <<< (W - 1)) - SW'(1);
    localparam logic signed [SW-1:0] VMIN = -(SW'(1) <<< (W - 1));
    localparam logic signed [W-1:0]  TH   = W'(THRESH_Q);
    localparam logic        [DB:0]   DCY  = {1'b0, DB'(DECAY_Q)};  // non-negative

    logic signed [PW-1:0] prod;
    logic signed [W-1:0]  v_leak;
    logic signed [SW-1:0] a, b, sum;
    logic signed [W-1:0]  v_int;

    // 1. leak  (prod[DB +: W] == prod >>> DB; |result| <= |v_in| so it fits in W)
    // A part-select is unsigned, and an unsigned operand would turn the whole
    // ternary unsigned (making >>> a logical shift), so it is cast back here.
    logic signed [W-1:0] leak_mul, leak_shift;
    assign prod       = v_in * $signed(DCY);
    assign leak_mul   = $signed(prod[DB +: W]);
    assign leak_shift = v_in - (v_in >>> SHIFT_K);
    assign v_leak     = (LEAK_MODE == 0) ? leak_mul : leak_shift;

    always @* begin  // always_comb in tools that support constant selects in it
        // 2. integrate with saturation
        a   = v_leak;                                  // sign-extend
        b   = i_in;                                    // sign-extend
        sum = a + b;
        if (sum > VMAX)      v_int = VMAX[W-1:0];
        else if (sum < VMIN) v_int = VMIN[W-1:0];
        else                 v_int = sum[W-1:0];

        // 3. fire and 4. reset
        spike = (v_int >= TH);
        if (spike) v_out = (RESET_MODE == 0) ? '0 : (v_int - TH);
        else       v_out = v_int;
    end
endmodule
