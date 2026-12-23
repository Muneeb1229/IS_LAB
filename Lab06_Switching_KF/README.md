# Quadrotor: Switching Kalman Filter versus ordinary KF

Based on DOC-20261101-WA0029.pdf and the uploaded whiteboard.
This is a standalone lab, not the earlier multi-agent PF/KF experiment.

## Start on Windows
Open a terminal in this folder.
Use the same Python interpreter for installation and execution:

    py -3.13 -m pip install -r requirements.txt
    py -3.13 main.py

Alternatively use your full Python313/python.exe path for both commands.
Avoid the MSYS2 Python interpreter if your packages were installed into Python 3.13.
Only NumPy and Matplotlib are needed; no SciPy dependency.
Ubuntu also needs python3-tk.

## Interface
- New / Reset applies settings and starts a new reproducible run.
- Play opens a separate large live 3D trajectory window.
- F11 toggles fullscreen in that window; Esc exits fullscreen.
- Step advances one sample; Run to end computes the entire 160-sample run.
- Tabs show position, velocity, attitude, angular rates, mode probabilities,
  and per-state RMSE. Live data lists true/estimated modes, probabilities,
  correctness, and instantaneous 3D position errors.
- Export writes every state and measurement to data.csv, per-state RMSE to
  rmse.csv, and sensor configuration, mode accuracy and detection delays to
  results.json. Save graph saves the current graph as PNG.
- Sensor models opens four independent sets of noise standard deviations.
  H matrices may also be customized by loading sensor_models.json after editing it.
  Loading or applying sensors resets the run.

## Model and indexing
State order:
[x,y,z,vx,vy,vz,phi,theta,psi,p,q,r].
Position is in metres; velocity m/s; angles radians; angular rates rad/s.
dt=0.1 s. All F, b, Q, Markov transition probabilities and sensor default
values are transcribed from the PDF.

True modes follow H(30), F(40), T(30), C(30), H(30).
For the reference's 0–15.9 s plot convention, the first generated transition
and observation are displayed at time 0.0. INITIAL is the state immediately
before that first generated sample; it is not an additional scored sample.
Switches therefore appear at 3, 7, 10 and 13 seconds.

The ordinary KF always uses the hover model and hover sensor assumptions.
The SKF uses an Interacting Multiple Model (IMM) approximation: Markov
prediction, mode-conditioned state/covariance mixing, four KF updates,
innovation likelihoods, posterior mode probabilities, and moment matching.
It does not receive the true mode sequence. Exact switching inference would
require an exponentially growing mixture; this implementation explicitly
uses four branches. The provided schedule is only used by the simulator
and scoring functions.

Both filters start from the supplied initial mean with the same declared
initial uncertainty: standard deviations
[.5,.5,.3,.2,.2,.2,.05,.05,.05236,.05,.05,.05].
Mode prior is uniform. These initial uncertainty choices were not specified
in the PDF and are explicit assumptions.

F is mode dependent, but Forward and Climb have identical F matrices in the
reference because their alpha/beta values match. Their b and Q differ.
Do not change F merely to make every matrix numerically different.

## Process-noise multiplier
The slider multiplies STANDARD DEVIATIONS before they are squared:

    Q_s(k) = diag((k * sigma_s)**2) = k**2 * Q_s(1)

At 10x, covariance becomes 100x; at 100x, it becomes 10,000x.
This scaling is used by the truth generator AND both filters' assumed Q.
It does not change R. Slider edits apply at New / Reset, so a run has one
consistent multiplier. Quick buttons select 1x, 10x and 100x.

The separate sensor-quality control multiplies covariance R by 1,2,4,8
(as requested in the PDF extension), NOT its standard deviation.

## Separate sensor models
Each mode owns an independent 4x12 H and diagonal R built from four noise
standard deviations. The uploaded PDF specifies the SAME values in every
mode, so the defaults are equal. No unprovided mode-specific numbers have
been invented. Edit the individual settings to create different models.
Channel count must remain four, with consistent channel ordering across
modes. True sensors use the true mode; SKF branches use their hypothesized
mode, and the ordinary KF uses hover.

Default readings are x, y, z and yaw. The PDF incorrectly calls all attitude
variables unmeasured in its results paragraph: yaw IS measured by its H.
The plots show measurements where the active H matrices all select the
corresponding state directly. With general custom H, arbitrary linear
measurement channels are not mislabeled as position readings.

## Interpretation
Although the whiteboard says "non-linear", the supplied equations are
mode-conditioned affine linear models. This simulator follows those
equations; it is not a nonlinear flight-dynamics simulator, EKF, or aircraft
controller. Angles are unwrapped linear states; no yaw wrap or physical
flight envelope is imposed. High noise may produce physically unrealistic
angles, altitude or trajectories. Such values are not secretly clipped.

RMSE is computed separately for all 12 states in their own units.
No arbitrary "position accuracy percentage" is used for this continuous
system. Mode accuracy is a percentage. Position error in the live table
is Euclidean distance in metres.
Detection delay is the first argmax match after each switch, before the
next true switch; null means not detected within the observed segment.
It is first detection, not a sustained-detection criterion.

## Validation and examples
    python -m unittest -v tests
    python benchmark.py

The benchmark runs 12 settings: Q multipliers 1,10,100 crossed with
R factors 1,2,4,8, using seed 7.
results/ includes the seed-7 runs for all 12 settings.
The runs for Q=1x,10x,100x at R=1 are Q1_R1, Q10_R1 and Q100_R1.
Measured mode accuracy in those runs was 76.875%, 63.125%, and 75.625%.
Higher noise does not guarantee a monotonic change in a single stochastic
run. Neither filter's superiority nor a fixed accuracy threshold is forced.

Eight automated tests check reference constants, multiplier semantics,
independent sensor configurations, finite normalized mode probabilities,
positive covariance, reproducibility, no true-mode input, equivalence to
a KF for identical models, and all plot types.
Native desktop window interaction was not tested in this headless environment.
