# Wave Neural Network

Private research experiments on a phase-only neural network: computation by
wave addition and interference instead of multiplying inputs by learned weights.

## Hypothesis

A conventional neuron computes a weighted sum, `sum(w_i * x_i)`.
This project tests a different primitive:

- each input is a unit-amplitude wave whose value is encoded in its phase;
- each connection learns only a phase offset, not a multiplicative weight;
- a neuron adds the incoming waves;
- constructive interference amplifies a pattern, destructive interference
  suppresses it;
- the magnitude after interference provides the nonlinearity;
- a constant reference wave acts as a bias.

In the pure version, amplitudes and coupling strengths stay fixed and only
phases are learned. The long-term motivation is physical hardware (optical,
acoustic, electronic oscillators, spin waves), where interference is performed
by physics rather than by digital multipliers.

## Experiments

### `phase_only_test.py`

Small tasks trained with evolution strategies (no backpropagation):

| Task | Result (5 seeds) |
| --- | --- |
| parity-4 | 100% in all runs |
| parity-5 | 93.8–100% |
| parity-6 | 89.1–98.4% |
| two moons | 98–99.5% test accuracy |

### `mnist_comparison.py`

MNIST, 20,000 training images, full 10,000-image test set, hidden width 32.
The phase model is gradient-trained here only to test representational capacity
at a parameter count where evolution strategies are impractical.

| Model | Parameters | Test accuracy |
| --- | ---: | ---: |
| Phase-only wave network | 25,440 | 83.82% |
| Standard MLP (ReLU) | 25,450 | 92.71% |
| AdderNet-style L1 network | 25,408 | 11.27% (training failed; not a fair baseline yet) |

Raw output: `mnist_results.json`. MNIST data is downloaded separately and is
not committed (`data/` is gitignored).

Both weak numbers above turned out to be recipe bugs, not architecture
limits (diagnosed 2026-12-30):

- The AdderNet attempt stacked two L1-distance layers with no normalisation.
  Mean absolute distance over 784 pixels concentrates tightly, so hidden
  activations were almost constant across samples. The original AdderNet
  recipe (BatchNorm + ReLU after the adder layer, conventional linear
  classifier) fixes it.
- The phase model initialised phases as normal(0, 0.7), concentrating them
  near 0 so cos(Phi) had mean ~0.78 and the 785 waves added coherently:
  initial logits were in the hundreds and softmax was saturated. Uniform
  phase init over the full circle fixes it (validation 94.20% vs 88.65% at
  H=32, 12 epochs).

### `scaling_comparison.py`

Same protocol for all models: 20,000 training images, full 10,000-image test
set, 25 epochs, Adam with cosine LR decay, 2 seeds, matched parameter counts.
AdderNet here follows the paper's recipe; its hidden layer uses only
subtraction/abs/addition, but BatchNorm and the linear classifier multiply.
The phase model uses no multiplication, normalisation or ReLU anywhere in the
forward pass. Recipe choices (AdderNet lr, phase init) were made on a 2k
validation split, not the test set.

Mean test accuracy:

| Hidden width | Parameters | Phase-only | AdderNet-style | MLP |
| ---: | ---: | ---: | ---: | ---: |
| 16 | ~12.7k | **94.11%** | 93.62% | 84.48%* |
| 32 | ~25.4k | 95.34% | **95.40%** | 94.54% |
| 64 | ~50.9k | 95.97% | **96.28%** | 95.06% |
| 128 | ~101.8k | 96.18% | **96.84%** | 96.67% |

\* MLP at H=16 collapsed on one seed (77.73% vs 91.24%).

Raw output: `scaling_results.json`.

The MLP column above is understated: on raw [-1, 1] inputs (mean -0.76) most
ReLUs died (69-81% at H=16). With per-pixel standardised inputs and lr=0.01,
the same MLP reaches 93.75% validation at H=16 with 0% dead ReLUs. The phase
model's H=16 lead over the MLP is therefore withdrawn pending an
equal-tuning, 5-seed rerun; its lead over AdderNet at H=16 (2 seeds) stands
as preliminary.

### `full_mnist_comparison.py`

Full 60,000-image training set, 25 epochs, single seed, MLP inputs
standardised (see above). Test accuracy:

| Hidden width | Phase-only | AdderNet-style | MLP |
| ---: | ---: | ---: | ---: |
| 16 | **95.95%** | 95.18% | 95.29% |
| 32 | 96.75% | **96.86%** | 96.72% |

Raw output: `full_mnist_results.json`. Single seed: differences of a few
tenths of a point are not yet evidence.

## Findings so far

- The architecture can represent and learn nontrivial functions; it is not
  limited to the XOR phase trick.
- Two ingredients appear essential: a constant reference wave (bias) and
  magnitude/energy readout after interference. Without magnitude readout,
  layers collapse toward a single linear complex transform.
- With uniform phase init, the phase model is competitive with AdderNet at
  small widths (ahead at H=16, within 0.1–0.3 points at H=32–64) and ahead of
  the MLP up to H=64, despite having no BatchNorm, ReLU or multiplicative
  classifier. It saturates earlier: H=64→128 gains only +0.21 points vs
  +0.57 for AdderNet and +1.61 for the MLP. Whether that is an architecture
  ceiling or a training/readout bottleneck is open.
- The first MNIST solution was fragile: quantizing learned phases to 32
  levels dropped accuracy to 24.5%, and Gaussian phase noise with sigma
  0.05 rad dropped it to roughly 15–43%. That model was also badly
  initialised, so robustness must be re-measured on the uniform-init model
  before any hardware or model-size claim. Preliminary PTQ on one retrained
  H=16 model (94.14% float): 8-bit phases 94.08%, 6-bit 93.86%, 4-bit
  84.32%; 64-level amplitude quantization 94.01%, 16-level 92.39%;
  shift-only magnitude approximation (31/32·max + 3/8·min) at 8 bits 92.50%.
  An integer inference path (uint8 phase addition with overflow as mod 2π,
  cos/sin tables, shift-based magnitude, amplitude×cos table) looks viable
  at 6–8 bits, but must be measured end-to-end, PTQ and QAT, before claiming
  "no hardware multiplication in the forward pass". Training is still float
  backpropagation; any such claim covers inference only.
- Digital simulation still uses trigonometric and complex arithmetic. These
  experiments test capacity and trainability, not energy efficiency.

## Open questions

1. Can phases be trained with a local rule instead of backpropagation or
   global evolution strategies?
2. How robust is the uniform-init model to phase quantization (4/8/16/32
   levels) and phase noise, and does noise/quantization-aware training help?
3. Why does accuracy saturate after H=64 — architecture ceiling, energy
   readout, or training recipe? What do depth and full MNIST / Fashion-MNIST
   training change?
4. Which physical substrate could implement addition/interference cheaply
   enough, including input encoding and readout costs?

## Related work

AdderNet (addition-only convolutions), photonic neural networks
(interferometers and phase shifters), oscillatory networks such as HORN,
wave-based physical neural networks, and spin-wave interference networks.
This project's narrow variant is fixed amplitudes with learned phases only.
