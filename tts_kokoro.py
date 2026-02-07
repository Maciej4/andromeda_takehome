import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro import KPipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", default="user_input.wav")
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument(
        "--lang",
        default="a",
        help="Kokoro lang_code: 'a' American English, 'b' British, etc.",
    )
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    pipeline = KPipeline(lang_code=args.lang)

    chunks = []
    for _i, (_gs, _ps, audio) in enumerate(
        pipeline(args.text, voice=args.voice, speed=args.speed, split_pattern=r"\n+")
    ):
        chunks.append(audio)

    if not chunks:
        raise RuntimeError("Kokoro produced no audio chunks")

    audio = np.concatenate(chunks).astype("float32")
    sr = 24000
    sf.write(str(out), audio, sr)
    print(f"Wrote {out} (sr={sr}, seconds={len(audio) / sr:.2f})")


if __name__ == "__main__":
    main()
