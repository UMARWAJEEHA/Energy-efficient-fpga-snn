// lif_neuron.sv
// Single registered LIF neuron: when en is high, one time step per clock.

module lif_neuron #(
    parameter int W          = 16,
    parameter int F          = 8,
    parameter int LEAK_MODE  = 0,
    parameter int DB         = 8,
    parameter int DECAY_Q    = 230,
    parameter int SHIFT_K    = 3,
    parameter int THRESH_Q   = 256,
    parameter int RESET_MODE = 0
) (
    input  logic                clk,
    input  logic                rst,     // synchronous, active high
    input  logic                en,
    input  logic signed [W-1:0] i_in,
    output logic signed [W-1:0] v,
    output logic                spike
);
    logic signed [W-1:0] v_next;
    logic                s_next;

    lif_core #(
        .W(W), .AW(W), .F(F), .LEAK_MODE(LEAK_MODE), .DB(DB),
        .DECAY_Q(DECAY_Q), .SHIFT_K(SHIFT_K), .THRESH_Q(THRESH_Q),
        .RESET_MODE(RESET_MODE)
    ) u_core (
        .v_in(v), .i_in(i_in), .v_out(v_next), .spike(s_next)
    );

    always_ff @(posedge clk) begin
        if (rst) begin
            v     <= '0;
            spike <= 1'b0;
        end else if (en) begin
            v     <= v_next;
            spike <= s_next;
        end else begin
            spike <= 1'b0;
        end
    end
endmodule
