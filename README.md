# Convolutional Neural Networks (CNN)

The convolutional-network bundle of the Silver numerical stack. It owns the
representation of a multi-channel feature map, the convolution family (direct,
grouped, pointwise and transposed), pooling, padding, normalization, elementwise
activations, resizing, channel gating, and the reusable network families built
from them: residual, stacked, dense-connectivity and depthwise-separable
networks, plus the box, suppression and region-sampling operations used by
image clients.

Everything here is plain Silver over `float64`. The bundle depends on the
dense numeric core (`ndarray`) and on nothing else.

## Ownership and layering

- **Layer:** neural-network libraries (layer 4 of the architecture in
  `artificial/NOTE.md`). It composes the numeric core of layer 2 and the
  reusable components it owns itself.
- **Depends on:** the numeric core bundle (`ndarray`) for the dense matrix,
  matrix multiplication, matrix–vector products, the reductions and the seeded
  random source, and the Silver standard library's `math` module.
- **Owns:** the multi-channel feature map; the convolution, transposed
  convolution, pooling, padding, normalization and activation operations;
  resizing and pixel rearrangement; the shared network blocks; the network
  families; and the box, suppression and region operations.
- **Must not duplicate:** matrix storage, matrix multiplication, matrix–vector
  products, softmax, reductions or the random source. Those come from the
  numeric core and are called here unchanged.
- **Must not contain:** training. There is no differentiation, no optimizer,
  no loss and no training loop. Weights are held as fields and set by the
  caller, or drawn from a caller-supplied random source with a caller-supplied
  scale.
- **No GPU path.** GPU execution is a separate design obligation in
  `NOTE.md`; the device kernels that an image application uses today live in
  that application, not in this bundle.

### Why this bundle takes no other bundle as a dependency

The transformer bundle currently hosts a dense-layer type and activation
functions, and its documentation asks later libraries to import them instead
of duplicating them. Importing them is not possible at acceptable cost:

1. a consumer of that bundle must declare **seven** bundles (the numeric core,
   token selection, quantization, model file, tokenization, a GPU compute
   surface and the transformer bundle itself), about 309 KB of bundles, and
   declare a native Vulkan module;
2. even with every one declared, the consumer build fails on the vendored
   model-file bundle with `Undefined variable 'this'`;
3. all three check programs of that bundle fail to build in the current tree
   (missing bundle declarations and an unknown method).

That bundle is mid-change and is not modified here. An image client must not
inherit a token-selection stack and a GPU surface to get a dense layer.
Consequently this bundle uses the shape the graph-network bundle established:
the classifier holds its weight matrix and bias directly and applies them with
the numeric core's matrix–vector product. The scale helpers of convolution and
activation are private to their modules so their names cannot collide with
another bundle's public names. When the shared layer library that the
architecture calls for exists, the transformer bundle and this bundle should
both import the dense layer and the scalar nonlinearities from it; that is an
owner decision for the project, not a change made here.

## Modules

| Module | Source file | Responsibility |
| --- | --- | --- |
| `feature_map` | `src/feature_map.sr` | The multi-channel two-dimensional map: storage over a dense matrix, shape checks, channel access, elementwise arithmetic, concatenation, slicing and cropping. |
| `padding` | `src/padding.sr` | Zero, reflect, replicate and circular padding on four sides, and the padding that preserves a convolution's window count. |
| `convolution` | `src/convolution.sr` | Two-dimensional cross-correlation by im2col and the shared matrix product, with stride, padding, dilation and groups; the transposed convolution by direct scatter. |
| `pooling` | `src/pooling.sr` | Maximum, average, adaptive maximum and adaptive average pooling, global pooling and the shared window-size rules. |
| `normalization` | `src/normalization.sr` | Batch normalization with running statistics and group normalization, including layer- and instance-style group counts. |
| `activation` | `src/activation.sr` | Elementwise nonlinearities over a feature map, with their scalar helpers kept private to the module. |
| `interpolation` | `src/interpolation.sr` | Nearest, bilinear and area resizing, and pixel shuffle and unshuffle. |
| `blocks` | `src/blocks.sr` | The convolution–normalization–activation unit, squeeze-and-excitation gating and channel scaling. |
| `residual_network` | `src/residual_network.sr` | Basic and bottleneck residual blocks, stage construction and the residual-network presets. |
| `stacked_network` | `src/stacked_network.sr` | Configurable plain convolution stacks with a classifier head. |
| `dense_network` | `src/dense_network.sr` | Dense blocks, channel concatenation, transitions and the dense-connectivity preset. |
| `depthwise_network` | `src/depthwise_network.sr` | Depthwise-separable and inverted-residual blocks and the mobile-style network preset. |
| `boxes` | `src/boxes.sr` | Box formats, areas, clipping, overlap, pairwise overlap and class offsets. |
| `suppression` | `src/suppression.sr` | Non-maximum suppression and class-aware suppression. |
| `region_of_interest` | `src/region_of_interest.sr` | Bilinear region alignment and region pooling over a feature map. |

The module names match their file names.

## Build and test

The compiler is the bootstrap compiler in `silverc-rs`. The manifests live at
the project root, one per artifact: `cnn.srp` builds the bundle and
`cnn_checks.srp` builds the check program. A manifest may not name a path
outside its own folder, so the numeric core is vendored under `deps/` and the
copy is refreshed when that bundle is rebuilt.

```powershell
# rebuild the numeric core and publish it into this project
& "E:\silver\silverc-rs\target\release\silverc.exe" "E:\silver\artificial\ndarray\ndarray.srp"
Copy-Item "E:\silver\artificial\ndarray\ndarray.qs" "E:\silver\artificial\cnn\deps\ndarray.qs" -Force

# rebuild the bundle
& "E:\silver\silverc-rs\target\release\silverc.exe" "E:\silver\artificial\cnn\cnn.srp"

# compile and run the checks
& "E:\silver\silverc-rs\target\release\silverc.exe" "E:\silver\artificial\cnn\cnn_checks.srp"
& "E:\silver\silverc-rs\target\release\silverc.exe" "E:\silver\artificial\cnn\model_checks.srp"
Set-Location "E:\silver\artificial\cnn\tests"
& ".\output\cnn_checks.exe"
& ".\output\model_checks.exe"
```

The bundle build parses every module it packs, but it does not type-check the
library's own imports; the check project is the real gate. It loads the bundle,
resolves the imports, type-checks the whole program and produces the
executable. The check program imports the exception names itself because the
self-hosted compiler does not carry a bundle's standard-library import to the
consumer (`language gaps/bundle_standard_library_dependency.md`).

## Validation performed

Two check programs assert every value they print and exit non-zero on the
first failed expectation. `tests/cnn_checks.sr` is the three-engine program;
`tests/model_checks.sr` is the model-family program, built by
`model_checks.srp`. The first covers, in small shapes:

| Area | What is checked |
| --- | --- |
| Feature maps | Shape and cell access, flattened positions, addition, scaling, channel concatenation and slicing, zero-valued construction, refusal of a negative shape and of an out-of-range cell. |
| Padding | Grid growth, zero padding, replication, reflection without repeating the edge, circular wrapping, same-window padding and the odd-extra rule. |
| Convolution | Corner weights with a bias, an identity 3×3 kernel under padding, a pointwise convolution over two channels, grouped convolution channel isolation, fan-in and fan-out, dilated output size and refusal of an oversized kernel. |
| Transposed convolution | A constant 2×2 kernel scattering into four cells, a stride of two separating input cells, and refusal of an output channel outside the group. |
| Boxes and suppression | Format conversion round trips, areas, clipping, intersection over union, pairwise overlap, class offsets, small-box removal, suppression order, strict threshold behaviour and stable handling of tied scores. |
| Region operations | Bilinear sampling at integer and half-pixel positions, spatial scale, region pooling maxima, and refusal of a malformed box. |
| Blocks | A plain convolution unit, activation after a negative weight, channel scaling, squeeze-and-excitation gating with identity weights, and a unit holding its normalization. |

`tests/model_checks.sr` checks the families at small shapes: an identity basic
residual block, a downsampling block, a bottleneck block, the eighteen- and
fifty-layer stage counts and feature widths, the eleven-layer stacked layout
and its 25088 flattened features, a two-block dense network, and a two-stage
depthwise network with its inverted residual block. Its classifier weights and
biases are set explicitly and their effect on the logits is checked.

The compiler results:

| Engine | `cnn_checks` | `model_checks` |
| --- | --- | --- |
| bootstrap compiler | passes | passes |
| self-hosted compiler | fails only at the check that relies on a constructor refusing a negative shape | passes |
| interpreter | passes | not run - its memory grows with loop iterations, so a network construction exceeds any safe cap |

The self-hosted exception is the recorded constructor-throw defect in
`language gaps/constructor_exception_handling.md`; it affects the same kind of
check in the graph-network bundle. Printed number *text* differs between the
engines (the interpreter writes `3.0` where a compiler writes `3`), so the
checks assert values with tolerances rather than comparing printed text. Every
interpreter run used a watchdog with a memory cap.

Six compiler behaviours shaped the code and checks; all are recorded under
`artificial/language gaps/`:

* a method call used as an array index faulted the compiled program with an
  access violation; the library binds the index to a local before indexing;
* a direct read of a command-line argument is treated as an address by both
  compilers, so any such value is bound to a typed local first;
* a chain of concatenations with side-effecting operands runs in opposite
  orders in the interpreter and the compilers, so no check chains two
  stateful calls in one expression;
* a bundled static method whose body calls another static method throws in the
  interpreter, so the activation entry points call a module-level function
  instead (`language gaps/bundled_static_method_dispatch.md`);
* a bundled static method returning `float64` yields the double's bits as an
  integer, so the scalar activation API is not used from compiled clients and
  the scalar work lives in a module-level free function
  (`language gaps/match_expression_float64.md`).

The check program keeps its shapes small because the interpreter's resident
memory grows with loop iterations (`language gaps/interpreter_loop_memory_growth.md`).

## Known limitations

- **Inference only.** Weights are set by the caller. There is no gradient,
  optimizer, loss, training loop or parameter initialization rule. The seeded
  factories take the caller's random source and scale.
- **One sample at a time.** `FeatureMap` is one sample; a batch is an array of
  maps and the caller owns it. Batch normalization exposes batch operations,
  but the layers themselves take one map.
- **Two spatial dimensions and one numeric type.** Maps have height, width and
  channels; there is no rank-four tensor, no views, no slices with strides and
  no `float32`. The n-dimensional array capability reserved for the numeric
  core is not implemented yet.
- **No model-file loading.** Weights must be written value by value. The
  model-file and safe-weight formats are separate libraries.
- **No dimension checks in the numeric core.** `Matrix.at` and `Matrix.set`
  index a flat buffer without checking the row and column. Every entry point
  in this bundle validates its shapes before reaching them; a caller that uses
  `planes()` directly takes on that obligation.
- **No GPU path.** The device kernels of the image application are not part of
  this bundle and are not reachable through it.
- **Not every architecture.** The model families are the reusable structural
  patterns, not a full registry of pretrained configurations. Variants that
  need deformable convolution, fractional pooling, bicubic resizing,
  attention blocks or segmentation heads are not implemented here.
- **Some scalar nonlinearities are implemented locally.** The tanh and error
  function helpers used by the activation functions have a second copy in the
  transformer bundle, which cannot be imported from it today. They are private
  to this bundle's activation module; see the ownership note above.
- **The scalar activation methods are not usable from a compiled client.**
  `Activation.value` and `Activation.valueWith` return a `float64` from a
  bundled static method and currently answer with the raw bits of the result
  under the compilers. The feature-map API (`Activation.apply` and
  `Activation.applyWith`) is the checked path; see the gap record named above.

## Ownership notes and future work

- The dense numeric core stays the single owner of dense storage, the matrix
  product, the matrix–vector product, softmax, the reductions and the seeded
  random source. A new block that needs one of them calls that bundle.
- The feature map adds shape to the core's matrix, not a second buffer. When a
  numeric library owns an n-dimensional array, this type should become a view
  of that array rather than a parallel container.
- The convolution family is the single owner of window building, pooling
  windows, padding modes and adaptive-window indices. A later network family
  that needs them imports them from this bundle rather than writing another
  set. The im2col build is a matrix of the numeric core; there is no second
  matrix product.
- The network families own their structure only: stage widths, block types,
  shortcuts and the classifier composition. They call the shared blocks and
  the numeric core and do not own another normalization, activation or
  pooling implementation.
- A shared layer library (layer 3) that owns the dense layer, the scalar
  activations and parameter initialization is the next architectural step.
  When it exists, the classifier and activation helpers of this bundle move to
  it and this bundle imports them.
- Capabilities not written here but belonging to this family later: training
  state, deformable convolution, fractional pooling, bicubic resizing,
  segmentation heads, detection heads, image preprocessing pipelines and
  weight loading.

## Study record

The behaviour of this bundle was studied through the migrator. The study
ports, their provenance and their limitations are recorded in
[`temporary ports/convolutional networks/`](../temporary%20ports/convolutional%20networks/README.md).
Every port is study material: no upstream source was copied into this bundle,
and every formula was written again in Silver.
