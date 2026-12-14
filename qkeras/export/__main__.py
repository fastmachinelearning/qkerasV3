# Copyright 2026 QKerasV3 contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Command line interface:  python -m qkeras.export {qonnx,litert,report,zoo} ..."""

from __future__ import annotations

import argparse
import os
import sys
import warnings


def _load(path):
    from ..utils import load_qmodel

    return load_qmodel(path, compile=False)


def _verify(model, args, tfl=None, mw=None):
    import numpy as np

    from .testing import random_inputs
    from .verify import compare_litert, compare_qonnx, exactness_report, keras_reference

    X = (
        np.load(args.data)
        if getattr(args, "data", None)
        else random_inputs(model, args.verify)
    )
    X = X[: args.verify]
    ref = keras_reference(model, X)
    if tfl is not None:
        for r in ("auto", "ref"):
            print("  LiteRT", compare_litert(model, tfl, X, resolver=r, ref=ref))
    if mw is not None:
        n = min(len(X), 32)
        print("  QONNX ", compare_qonnx(model, mw, X[:n], ref=[r[:n] for r in ref]))
    print(exactness_report(model))


def main(argv=None):
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    warnings.filterwarnings("ignore")

    p = argparse.ArgumentParser(
        prog="qkeras-export", description="QKerasV3 -> QONNX / bit-exact LiteRT"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("qonnx", help="export to QONNX")
    a.add_argument("model")
    a.add_argument("-o", "--out")
    a.add_argument("--batch", type=int, default=1)
    a.add_argument("--io-layout", choices=["keras", "onnx"], default="keras")
    a.add_argument("--bn-mode", choices=["affine", "batchnorm"], default="affine")
    a.add_argument(
        "--verify",
        type=int,
        default=0,
        metavar="N",
        help="compare on N random (or --data) samples",
    )
    a.add_argument("--data", help=".npy file with input samples")

    b = sub.add_parser("litert", help="export to LiteRT (.tflite)")
    b.add_argument("model")
    b.add_argument("-o", "--out")
    b.add_argument("--mode", choices=["exact", "int8"], default="exact")
    b.add_argument("--batch", type=int, default=1)
    b.add_argument("--calib", help=".npy calibration inputs (int8 mode)")
    b.add_argument("--int8-io", action="store_true")
    b.add_argument("--verify", type=int, default=0, metavar="N")
    b.add_argument("--data", help=".npy file with input samples")

    r = sub.add_parser("report", help="per-layer bit-exactness certificate")
    r.add_argument("model")

    z = sub.add_parser("zoo", help="model zoo")
    zs = z.add_subparsers(dest="zcmd", required=True)
    zs.add_parser("list")
    ze = zs.add_parser("export", help="build zoo models and export them")
    ze.add_argument("names", nargs="*", help="default: all")
    ze.add_argument("--out", default="zoo_export")
    ze.add_argument("--w-bits", type=int, default=8)
    ze.add_argument("--a-bits", type=int, default=8)
    ze.add_argument("--formats", default="keras,qonnx,litert")
    ze.add_argument("--verify", type=int, default=0, metavar="N")

    args = p.parse_args(argv)

    if args.cmd == "zoo":
        from .. import zoo

        if args.zcmd == "list":
            zoo.list_models()
            return 0
        from .litert import to_litert
        from .qonnx import to_qonnx

        os.makedirs(args.out, exist_ok=True)
        fm = set(args.formats.split(","))
        for name in args.names or zoo.list_models(False):
            m = zoo.get(name, w_bits=args.w_bits, a_bits=args.a_bits)
            base = os.path.join(args.out, name)
            tfl = mw = None
            if "keras" in fm:
                m.save(base + ".keras")
            if "qonnx" in fm:
                mw = to_qonnx(m, base + ".onnx")
            if "litert" in fm:
                tfl = to_litert(m, base + ".tflite")
            print(f"{name}: {m.count_params()} params -> {base}.*")
            if args.verify:
                from .testing import randomize_bn

                randomize_bn(m)
                tfl = to_litert(m) if tfl is not None else None
                mw = to_qonnx(m) if mw is not None else None
                _verify(m, args, tfl, mw)
        return 0

    model = _load(args.model)
    stem = os.path.splitext(args.model)[0]
    if args.cmd == "report":
        from .verify import exactness_report

        print(exactness_report(model))
        return 0
    if args.cmd == "qonnx":
        from .qonnx import to_qonnx

        out = args.out or stem + ".onnx"
        mw = to_qonnx(
            model,
            out,
            batch_size=args.batch,
            io_layout=args.io_layout,
            bn_mode=args.bn_mode,
        )
        print(f"wrote {out}")
        if args.verify:
            if args.io_layout != "keras":
                print("  (verification needs --io-layout keras)")
            else:
                _verify(model, args, mw=mw)
        return 0
    if args.cmd == "litert":
        import numpy as np

        from .litert import to_litert

        out = args.out or stem + ".tflite"
        calib = None
        if args.mode == "int8":
            if not args.calib:
                print("int8 mode needs --calib inputs.npy", file=sys.stderr)
                return 2
            calib = list(np.load(args.calib))
        tfl = to_litert(
            model,
            out,
            mode=args.mode,
            batch_size=args.batch,
            representative_data=calib,
            int8_io=args.int8_io,
        )
        print(f"wrote {out} ({len(tfl) / 1024:.1f} KiB)")
        if args.verify:
            _verify(model, args, tfl=tfl)
        return 0
    return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
