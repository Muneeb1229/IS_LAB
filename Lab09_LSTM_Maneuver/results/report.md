# Option-1 Quadcopter Temporal Maneuver Recognition — Results

Shapes: X_train (1260, 20, 12), X_validation (270, 20, 12), X_test (270, 20, 12)

## Results summary

| Model | Architecture | Params | Test acc | Macro-P | Macro-R | Macro-F1 | Best epoch | Train time |
|---|---|---|---|---|---|---|---|---|
| Current-state MLP | `12 → 32 → 5` | 581 | 0.4000 [0.344–0.459] | 0.374 | 0.400 | 0.3839 [0.336–0.432] | 30 | 0.60 s (30 ep) |
| Flattened-sequence MLP | `240 → 64 → 5` | 15,749 | 0.9778 [0.959–0.993] | 0.978 | 0.978 | 0.9778 [0.958–0.993] | 29 | 0.72 s (30 ep) |
| LSTM network | `LSTM 12→32 → 5` | 6,053 | 0.9444 [0.915–0.970] | 0.945 | 0.944 | 0.9444 [0.914–0.969] | 30 | 1.50 s (30 ep) |

*Uncertainty: 95% bootstrap CI (point estimate [lower–upper]).*

### Which model estimates each maneuver best? (test recall)

- **STRAIGHT** → Current-state MLP, Flattened-sequence MLP, LSTM network (recall 1.00)
- **TURN_ENTRY** → LSTM network (recall 0.98)
- **STEADY_TURN** → Flattened-sequence MLP (recall 0.98)
- **TURN_EXIT** → Flattened-sequence MLP (recall 0.94)
- **S_TURN** → Flattened-sequence MLP, LSTM network (recall 1.00)
- Current-state MLP: easiest **STRAIGHT** (1.00), hardest **S_TURN** (0.19)
- Flattened-sequence MLP: easiest **STRAIGHT** (1.00), hardest **TURN_EXIT** (0.94)
- LSTM network: easiest **STRAIGHT** (1.00), hardest **STEADY_TURN** (0.83)

## Reflection

**1. Why is the LSTM input (20, 12) rather than (12,)?**  
Each label describes how the maneuver *evolves* over a two-second window (rising, level, falling or sign-reversing yaw rate). A single 12-value snapshot cannot show a trend: TURN_ENTRY and TURN_EXIT can end with almost identical yaw rate and bank angle. Giving the LSTM 20 time steps × 12 features lets it see the history that defines the class.

**2. What are h_t and c_t — are they the maneuver label?**  
No. h_t (hidden state) and c_t (cell state) are learned internal memory vectors (32 values each in the lab model) that the LSTM updates at every step from the current observation and the previous memory. They are neither the physical quadcopter state nor the label; the label comes from the Linear(H→5) layer applied to the final output. Both start at zero for every independent sequence.

**3. Which classes did the current-state MLP confuse? Why?**  
Current-state MLP: 40.0% accuracy, macro-F1 0.384. Largest confusions: **STEADY_TURN → TURN_ENTRY** (17); **S_TURN → TURN_EXIT** (15); **S_TURN → TURN_ENTRY** (15); **STEADY_TURN → TURN_EXIT** (13). STRAIGHT is easy because its final yaw rate and roll are near zero, but the four turning classes have overlapping final yaw-rate / bank-angle distributions and random turn direction, so one snapshot cannot tell whether the turn is being entered, held, exited or reversed.

**4. Which classes did the LSTM confuse?**  
LSTM: 94.4% accuracy, macro-F1 0.944. Largest confusions: **STEADY_TURN → TURN_EXIT** (9); **TURN_EXIT → STEADY_TURN** (5); **TURN_ENTRY → STRAIGHT** (1). Remaining errors are typically between neighbouring phases whose trends are weak or noisy within the window (e.g. a slow entry vs. a steady turn).

**5. Does an LSTM always beat a feedforward network that sees the whole sequence?**  
No. The flattened-sequence MLP (240 inputs) reached 97.8% accuracy, macro-F1 0.978, compared with the LSTM's 94.4% accuracy, macro-F1 0.944. Both receive identical history; they only differ in *how* they process it. For a short fixed-length window a sufficiently large MLP can learn the mapping directly. Recurrence helps more with long or variable-length sequences and parameter sharing over time, but it does not guarantee higher accuracy. The key contrast in this lab is *snapshot vs. history*, not *MLP vs. LSTM*.

## Limitations

Synthetic, pedagogical data with simplified coordinated-turn kinematics. Results do not establish that the same model would work on a real quadcopter; 'tracking' here means successive window-level predictions along each test flight.