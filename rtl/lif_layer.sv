// lif_layer.sv
// Fully connected layer of N_OUT LIF neurons driven by N_IN input spikes.
// Time-multiplexed: one shared lif_core, membranes and weights in memories
// that synthesis tools map to BRAM / distributed RAM.
//
// Protocol: pulse `start` for one cycle with `in_spikes` valid. The layer
// accumulates, for each output neuron j, the weights of inputs that spiked,
// then applies one LIF update. When finished it pulses `done`; `out_spikes`
// holds that time step's output spikes until the next `start`.
//
// Latency: N_OUT * (N_IN + 1) + 2 cycles per time step, start to done
// (dense scan; verified in sim/tb_lif_layer.py).
// `sop_count` counts synaptic operations actually performed (active
// input x output pairs); it is the event-driven work an optimized
// scheduler would do and is the usual normalizer for energy per SOP.
//
// Bit-exact with python/snnfx/layer.py:FixedLayer.

module lif_layer #(
    parameter int    N_IN        = 16,
    parameter int    N_OUT       = 8,
    parameter int    W           = 16,
    parameter int    WW          = 8,     // weight width
    parameter int    F           = 8,
    parameter int    LEAK_MODE   = 0,
    parameter int    DB          = 8,
    parameter int    DECAY_Q     = 230,
    parameter int    SHIFT_K     = 3,
    parameter int    THRESH_Q    = 256,
    parameter int    RESET_MODE  = 0,
    parameter string WEIGHT_FILE = "weights.hex"
) (
    input  logic             clk,
    input  logic             rst,
    input  logic             start,
    input  logic [N_IN-1:0]  in_spikes,
    output logic             busy,
    output logic             done,
    output logic [N_OUT-1:0] out_spikes,
    output logic [31:0]      sop_count
);
    localparam int IW = (N_IN  > 1) ? $clog2(N_IN)  : 1;
    localparam int JW = (N_OUT > 1) ? $clog2(N_OUT) : 1;
    localparam int AW = ((WW + IW + 1) > W) ? (WW + IW + 1) : W;   // accumulator
    localparam int NW = N_OUT * N_IN;

    // memories
    logic signed [WW-1:0] wmem [0:NW-1];
    logic signed [W-1:0]  vmem [0:N_OUT-1];
    initial $readmemh(WEIGHT_FILE, wmem);

    typedef enum logic [1:0] {IDLE, ACC, UPD, FIN} state_t;
    state_t state;

    logic [N_IN-1:0]      sp;
    logic [IW-1:0]        i;
    logic [JW-1:0]        j;
    logic signed [AW-1:0] acc;
    logic signed [AW-1:0] wext;
    logic signed [W-1:0]  v_cur, v_next;
    logic                 s_next;

    always_comb begin
        wext  = wmem[j * N_IN + i];   // sign-extend
        v_cur = vmem[j];
    end

    lif_core #(
        .W(W), .AW(AW), .F(F), .LEAK_MODE(LEAK_MODE), .DB(DB),
        .DECAY_Q(DECAY_Q), .SHIFT_K(SHIFT_K), .THRESH_Q(THRESH_Q),
        .RESET_MODE(RESET_MODE)
    ) u_core (
        .v_in(v_cur), .i_in(acc), .v_out(v_next), .spike(s_next)
    );

    assign busy = (state != IDLE);

    always_ff @(posedge clk) begin
        done <= 1'b0;
        if (rst) begin
            state      <= IDLE;
            i          <= '0;
            j          <= '0;
            acc        <= '0;
            out_spikes <= '0;
            sop_count  <= '0;
            for (int k = 0; k < N_OUT; k++) vmem[k] <= '0;
        end else begin
            case (state)
                IDLE: if (start) begin
                    sp         <= in_spikes;
                    out_spikes <= '0;
                    i          <= '0;
                    j          <= '0;
                    acc        <= '0;
                    state      <= ACC;
                end
                ACC: begin
                    if (sp[i]) begin
                        acc       <= acc + wext;
                        sop_count <= sop_count + 32'd1;
                    end
                    if (i == IW'(N_IN - 1)) state <= UPD;
                    else                    i     <= i + 1'b1;
                end
                UPD: begin
                    vmem[j]       <= v_next;
                    out_spikes[j] <= s_next;
                    acc           <= '0;
                    i             <= '0;
                    if (j == JW'(N_OUT - 1)) state <= FIN;
                    else begin
                        j     <= j + 1'b1;
                        state <= ACC;
                    end
                end
                FIN: begin
                    done  <= 1'b1;
                    state <= IDLE;
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
