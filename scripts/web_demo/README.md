# Web demo build scripts

These scripts build the interactive demo of the project page (`docs/`). They need `onnx`, `onnxruntime` and
`scipy` in addition to `requirements.txt`, and the GraspNet-1Billion scenes for the examples.

```bash
# ONNX export of the completer and the decoder (onnxruntime-web, wasm), with an end-to-end IoU check
python scripts/web_demo/export_web_models.py . checkpoints/asap_completer.pt <out>
# float16 storage of the completer weights (computation stays float32): docs/static/models/asap_completer.onnx
python scripts/web_demo/fp16_weights.py <out>/asap_completer_fp32.onnx docs/static/models/asap_completer.onnx
cp <out>/asap_decoder.onnx docs/static/models/
# precomputed example results (feed-forward and OTR) for every object of the example frames
python scripts/web_demo/make_examples.py . checkpoints/asap_completer.pt <GraspNet root> docs/static/demo/examples
```

On the 8 demo views of `demo_data/`, the exported networks give a mean IoU of 0.658 (float32) and 0.661
(float16 weights), against 0.662 with the cached completions of the paper (batch-size effects of the completer,
see the main README). The browser repeats the real-sensor preprocessing of the paper (eroded mask, outlier removal,
RANSAC support plane, y-up gravity frame) in `docs/static/demo/asap-demo.js` and runs the feed-forward pipeline
only (OTR needs gradients).
