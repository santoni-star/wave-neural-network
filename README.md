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

## Findings so far

- The architecture can represent and learn nontrivial functions; it is not
  limited to the XOR phase trick.
- Two ingredients appear essential: a constant reference wave (bias) and
  magnitude/energy readout after interference. Without magnitude readout,
  layers collapse toward a single linear complex transform.
- The MNIST solution is fragile: quantizing learned phases to 32 levels drops
  accuracy to 24.5%, and Gaussian phase noise with sigma 0.05 rad drops it to
  roughly 15–43%. The learned solution relies on precise interference
  cancellations. Noise-aware or quantization-aware training is required before
  any hardware claim.
- Digital simulation still uses trigonometric and complex arithmetic. These
  experiments test capacity and trainability, not energy efficiency.

## Open questions

1. Can phases be trained with a local rule instead of backpropagation or
   global evolution strategies?
2. Does noise/quantization-aware training recover robustness at 4–16 phase
   levels?
3. How does accuracy scale with hidden width, depth, and full MNIST /
   Fashion-MNIST training?
4. What is a fair AdderNet baseline under the same parameter budget?
5. Which physical substrate could implement addition/interference cheaply
   enough, including input encoding and readout costs?

## Related work

AdderNet (addition-only convolutions), photonic neural networks
(interferometers and phase shifters), oscillatory networks such as HORN,
wave-based physical neural networks, and spin-wave interference networks.
This project's narrow variant is fixed amplitudes with learned phases only.
