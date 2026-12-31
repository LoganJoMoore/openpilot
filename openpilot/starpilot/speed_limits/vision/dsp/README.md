# Signs on the DSP

The comma has a third processor, the compute DSP, that nothing else uses while driving. When its library is installed, the
sign process finds and reads signs there, about six times a second in five parts of the picture, with or without a Jetson.
There is no setting. Without the library, or when anything about it fails, signs are read as before: on the graphics chip
while a Jetson drives, else on the processor.

## What has to be in `/data/starpilot-sign-dsp`

| file | from |
| --- | --- |
| `libhexagon_nn_skel_v65.so` | Hexagon NN library v1.20.0.1, published by Google for TensorFlow Lite, under Qualcomm's licence |
| `libcdsprpc.so`, `libcdsp_default_listener.so` | Qualcomm's runtime for this chip |
| `sign_dsp` | built from `sign_dsp.c` |

**These files are not part of this repository and must not be added to it.** Their licence does not clearly allow passing
them on. Whoever wants them has to get them and accept their terms personally. The folder is outside `/data/openpilot`, so
updates and reinstalls leave it alone.

Build the helper on the comma, with the headers of the same library version in `hexagon/`:

    clang -O2 -w -Ihexagon sign_dsp.c -L/data/starpilot-sign-dsp -lcdsprpc -ldl -o /data/starpilot-sign-dsp/sign_dsp

To switch it off: `touch /data/starpilot-sign-dsp/off`.

## The models

`dsp_sign_finder.hxn` is the finder that is also in `traffic_signs_us_detector.onnx`, in 8 bit. `dsp_sign_reader.hxn` is
`speed_limit_us_sign_reader.onnx` in 8 bit. Both are plain lists of layers. Everything in them is turned by 180 degrees,
because the library pads pictures on the other side than the training did; `hexagon_signs.py` turns pictures and answers.
`dsp_sign_finder.npz` holds the steps of the finder's answers and the small layers that stay on the processor.
