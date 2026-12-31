# Wave Neural Network

Open research experiments on a **phase-only neural network**: computation by
wave addition and interference instead of multiplying inputs by learned
weights.

Status: early research hypothesis with encouraging small-scale results, not a
proven breakthrough. The experiments below include two recipe bugs that were
found and fixed along the way; they are documented because they changed the
conclusions.

## Hypothesis

A conventional neuron computes a weighted sum, `sum(w_i * x_i)`.
This project tests a different primitive:

- each input is a unit-amplitude wave whose value is encoded in its phase;
- each connection learns only a **phase offset**, not a multiplicative weight;
- a neuron adds the incoming waves;
- constructive interference amplifies a pattern, destructive interference
  suppresses it;
- the magnitude after interference provides the nonlinearity;
- a constant reference wave acts as a bias.

In the pure version, amplitudes and coupling strengths stay fixed and only
phases are learned. The long-term motivation is twofold: an integer inference
path built from additions, shifts and lookup tables, and physical hardware
(optical, acoustic, electronic oscillators, spin waves) where interference is
performed by physics rather than by digital multipliers.

## Architecture used in the MNIST experiments

One hidden layer, `784 -> H -> 10` (the phase model is `785 -> H -> 10`,
counting the reference wave):

- **Phase-only:** pixel `x` becomes phase `theta = pi*(x+1)/2`; hidden unit
  activation is the interference magnitude `|sum exp(i*(theta+Phi))| / sqrt(785)`;
  class logit is interference energy `|sum a_i exp(i*Psi_i)|^2 / H`.
  No BatchNorm, no ReLU, no multiplicative classifier.
- **AdderNet-style baseline:** hidden response `-mean_j |x_j - F_ji|`
  (subtraction/abs/addition), then BatchNorm + ReLU and a conventional linear
  classifier, following the AdderNet paper's recipe. BatchNorm and the
  classifier do multiply.
- **MLP baseline:** ReLU hidden layer, linear classifier, per-pixel
  standardised inputs (see the dead-ReLU note below).

Parameter counts are matched: at H=16, phase 12,720 / AdderNet 12,746 /
MLP 12,730. The phase model has slightly *fewer* parameters; any size
advantage would come from bits per parameter, not parameter count.

## Results

### Small tasks (`phase_only_test.py`)

Trained with evolution strategies (no backpropagation), 5 seeds:

| Task | Result |
| --- | --- |
| parity-4 | 100% in all runs |
| parity-5 | 93.8–100% |
| parity-6 | 89.1–98.4% |
| two moons | 98–99.5% test accuracy |

### Width scaling, 20k training images (`scaling_comparison.py`)

25 epochs, Adam with cosine LR decay, 2 seeds, matched parameter counts.
Mean test accuracy on the full 10,000-image test set:

| Hidden width | Parameters | Phase-only | AdderNet-style | MLP |
| ---: | ---: | ---: | ---: | ---: |
| 16 | ~12.7k | **94.11%** | 93.62% | 84.48%* |
| 32 | ~25.4k | 95.34% | **95.40%** | 94.54%* |
| 64 | ~50.9k | 95.97% | **96.28%** | 95.06%* |
| 128 | ~101.8k | 96.18% | **96.84%** | 96.67%* |

\* The MLP column is understated: on raw [-1, 1] inputs (mean -0.76) most
ReLUs died (69–81% at H=16). The corrected MLP below uses standardised
inputs. The phase model also saturates earlier than the baselines
(H=64→128: +0.21 points vs +0.57 AdderNet, +1.61 MLP), which is an open
question: architecture ceiling, energy readout, or training recipe.

Raw output: `scaling_results.json`.

### Full MNIST, 60k training images (`full_mnist_comparison.py`)

25 epochs, MLP inputs standardised with lr=0.01. Mean ± std over 5 seeds,
from the GitHub Actions matrix run (30 jobs, all successful; local runs
agreed within ~0.1 points):

| Hidden width | Phase-only | AdderNet-style | MLP |
| ---: | ---: | ---: | ---: |
| 16 | **95.79 ± 0.19%** | 95.25 ± 0.17% | 95.27 ± 0.15% |
| 32 | **96.87 ± 0.15%** | 96.58 ± 0.19% | 96.58 ± 0.17% |

At H=16 the phase model leads both baselines by ~0.5 points, several times
the seed-to-seed std, and wins on every paired seed. At H=32 the lead is
~0.3 points. Recipe choices for all three models (AdderNet lr, phase init,
MLP standardisation and lr) were made on a 2k validation split, not the
test set.

Raw output: `full_mnist_actions_results.json` (all 30 runs),
`full_mnist_results.json` (local seed 0).

### Fashion-MNIST, same protocol (`fashion_mnist_comparison.py`)

60k training images, 25 epochs, 5 seeds, GitHub Actions matrix (30/30 jobs
successful). Learning rates were re-checked on an 18k/2k validation split
before the run (phase lr=0.02, MLP lr=0.01, AdderNet lr=0.02; validation
87.45 / 87.00 / 87.20% at H=32), so no model kept a recipe tuned only on
digits. Mean ± std test accuracy:

| Hidden width | Phase-only | AdderNet-style | MLP |
| ---: | ---: | ---: | ---: |
| 16 | **87.55 ± 0.17%** | 85.27 ± 0.07% | 86.28 ± 0.20% |
| 32 | **88.41 ± 0.24%** | 86.78 ± 0.17% | 87.30 ± 0.11% |
| 64 | **89.13 ± 0.16%** | 87.16 ± 0.11% | 88.50 ± 0.06% |
| 128 | **89.58 ± 0.12%** | 87.54 ± 0.15% | 89.13 ± 0.23% |

The phase model's lead is larger here than on MNIST: +1.27 points over MLP
and +2.27 over AdderNet at H=16, +1.12 and +1.63 at H=32, winning every
paired seed at both widths. The H=64/128 rows come from a later
scaling+conv matrix (46/46 jobs successful; learning rates re-checked on
the validation split first: phase 0.03, MLP 0.003, AdderNet 0.03). There
is no early saturation on Fashion-MNIST: phase accuracy keeps rising
87.55 → 88.41 → 89.13 → 89.58 across H=16–128, and it beats MLP on all
five paired seeds at both new widths (paired mean +0.63 points at H=64,
+0.45 at H=128), though the lead over MLP narrows as width grows.
Caveats: 25 epochs may undertrain the baselines relative to longer
schedules, and Fashion-MNIST is still centred grayscale with no
background or colour. Raw output: `fashion_mnist_actions_results.json`.

### Phase convolution, single layer (`phase_conv_comparison.py`)

Same Fashion-MNIST protocol, one 5×5 convolutional layer with 128
channels and global average pooling, 25 epochs, 5 seeds, from the same
scaling+conv matrix. Parameter counts are matched (phaseconv 4,608 /
conv 4,618 / adderconv 4,746). Learning rates were chosen on the
validation split (phaseconv 0.1, conv 0.08, adderconv 0.05), and a
float64 gradient check passed for all three models before the run.
Mean ± std test accuracy:

| Model | Test accuracy |
| --- | ---: |
| Phase convolution | 75.54 ± 0.95% |
| AdderNet-style convolution | 79.93 ± 1.91% |
| Ordinary convolution (ReLU) | **84.67 ± 0.39%** |

This is the weak spot so far: the dense phase layer scales, but the
convolutional frame lags ordinary convolution by ~9.1 points and
adderconv by ~4.4. Whether that is the architecture (magnitude readout
after local interference, global average pooling) or the training recipe
is unresolved. Raw output: `phase_conv_actions_results.json`.

### Quantization and integer inference (preliminary, single seed)

Post-training quantization of one retrained H=16 phase model (94.14% float,
20k training subset):

| Change | Test accuracy |
| --- | ---: |
| 8-bit phases (256 steps) | 94.08% |
| 6-bit phases (64 steps) | 93.86% |
| 4-bit phases (16 steps) | 84.32% |
| 64-level amplitude quantization | 94.01% |
| 16-level amplitude quantization | 92.39% |
| Shift-only magnitude approx. (31/32·max + 3/8·min), 8-bit phases | 92.50% |

Phases are angles, so they quantize naturally: an H=16 model is ~12.7 KB at
8 bits/phase, ~9.5 KB at 6 bits. But int8-MLP is also 12.7 KB, so there is
no size advantage at 8 bits; an advantage exists only if phases tolerate
4–6 bits better than MLP/AdderNet weights do. That accuracy-per-byte
comparison against quantized baselines has not been run yet.

An integer inference path looks viable at 6–8 bits: uint8 phase addition
(overflow is mod 2π for free), cos/sin lookup tables, shift-based magnitude
approximation, and an amplitude×cos table for the output layer. It must be
measured end-to-end (PTQ, then QAT) before claiming "no hardware
multiplication in the forward pass". Training is still float
backpropagation; any such claim covers inference only. On conventional
CPU/GPU hardware, where FMA units make multiplication cheap, no speed or
energy advantage has been measured or should be assumed.

## Two recipe bugs that changed the conclusions

1. **AdderNet collapse (11.27%).** The first attempt stacked two L1-distance
   layers with no normalisation. Mean absolute distance over 784 pixels
   concentrates tightly, so hidden activations were almost constant across
   samples. BatchNorm + ReLU + linear classifier (the paper's recipe) fixes
   it: 94.75% validation at H=32.
2. **Phase init (83.82%).** Phases initialised as normal(0, 0.7) concentrate
   near 0, so cos(Phi) has mean ~0.78 and the 785 waves add coherently:
   initial logits in the hundreds, softmax saturated. Uniform phase init
   over the full circle fixes it: validation 94.20% vs 88.65% at H=32.
   The same bug caused the early quantization fragility (32 phase levels →
   24.5%); with uniform init, 6-bit phases lose only ~0.3 points.

## Limitations and stop criteria

- MNIST is a saturated toy task. Nothing here is proven until the model
  survives Fashion-MNIST/CIFAR, depth, and convolutions.
- No local learning rule yet: training uses backpropagation (or evolution
  strategies on small tasks). A local phase-learning rule is a core open
  question, not a detail.
- No measured hardware advantage. Digital simulation still multiplies
  (magnitude sqrt, energy squares, matmuls); the integer path is designed
  and partially measured, not yet benchmarked for time/energy.
- Saturation after H=64 on the 20k MNIST subset did not repeat on
  Fashion-MNIST up to H=128, but the lead over MLP narrows with width.
- The single-layer phase convolution lags ordinary convolution by
  ~9 points at matched parameters (see above).

Planned kill criteria: archive the project if (1) the small-width advantage
does not hold under equal tuning on harder data, (2) QAT cannot recover
4–6-bit accuracy within ~0.5 points, (3) depth/convolution collapses, or
(4) no local learning rule is found and only an inference trick remains.

## Roadmap

1. Longer training schedules and width scaling on Fashion-MNIST, then
   CIFAR-10 (needs convolutions).
2. End-to-end integer inference: PTQ then QAT at 8/6/4 bits, accuracy-per-byte
   against quantized MLP/AdderNet.
3. Phase convolution and depth; audio classification as the first non-image
   test.
4. Local learning rule for phases.
5. Longer term, if the architecture proves itself: spectral vocoder and
   TTS components, where phase parameters are native to the signal.

## Reproducing

```bash
python3 phase_only_test.py          # small tasks, evolution strategies
python3 scaling_comparison.py       # width scaling, 20k subset
python3 full_mnist_comparison.py    # full 60k MNIST
```

MNIST data is downloaded separately and not committed (`data/` is
gitignored; set `MNIST_PATH` to point elsewhere). The GitHub Actions workflow
(`.github/workflows/mnist.yml`, manual dispatch) runs the full
model × width × seed matrix and uploads results as artifacts.

## Related work

AdderNet (addition-only convolutions), photonic neural networks
(interferometers and phase shifters), oscillatory networks such as HORN,
wave-based physical neural networks, and spin-wave interference networks.
This project's narrow variant is fixed amplitudes with learned phases only.
