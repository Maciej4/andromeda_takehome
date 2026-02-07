"""Room acoustic presets and simulation via pyroomacoustics."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyroomacoustics as pra
import soundfile as sf


@dataclass
class RoomPreset:
    dimensions: list[float]    # [x, y, z] in metres
    materials: dict            # pyroomacoustics material per wall
    source_pos: list[float]    # resident position [x, y, z]
    receiver_pos: list[float]  # Abi microphone position [x, y, z]
    label: str                 # human-readable description


PRESETS: dict[str, RoomPreset] = {
    "clean_1m": RoomPreset(
        dimensions=[4.0, 3.0, 2.8],
        materials={
            "ceiling": pra.Material("hard_surface"),
            "floor": pra.Material("carpet_tufted_9.5mm"),
            "east": pra.Material("curtains_cotton_0.5"),
            "west": pra.Material("curtains_cotton_0.5"),
            "north": pra.Material("curtains_cotton_0.5"),
            "south": pra.Material("curtains_cotton_0.5"),
        },
        source_pos=[2.0, 1.5, 1.5],
        receiver_pos=[3.0, 1.5, 1.2],
        label="Quiet bedroom, 1 m, absorptive surfaces",
    ),
    "reverb_1m": RoomPreset(
        dimensions=[4.0, 3.0, 2.8],
        materials={
            "ceiling": pra.Material("hard_surface"),
            "floor": pra.Material("hard_surface"),
            "east": pra.Material("hard_surface"),
            "west": pra.Material("hard_surface"),
            "north": pra.Material("hard_surface"),
            "south": pra.Material("hard_surface"),
        },
        source_pos=[2.0, 1.5, 1.5],
        receiver_pos=[3.0, 1.5, 1.2],
        label="Hard-walled room, 1 m, highly reverberant",
    ),
}


def apply_room_acoustics(
    pcm_i16: np.ndarray,
    sample_rate: int,
    preset_name: str,
) -> np.ndarray:
    """Apply a room acoustic preset to int16 PCM audio.

    Returns int16 PCM at the same sample rate.
    """
    preset = PRESETS[preset_name]

    room = pra.ShoeBox(
        preset.dimensions,
        fs=sample_rate,
        materials=preset.materials,
        max_order=17,
        ray_tracing=False,
        air_absorption=True,
    )

    audio_f32 = pcm_i16.astype(np.float32) / 32767.0
    room.add_source(preset.source_pos, signal=audio_f32)
    room.add_microphone(preset.receiver_pos)
    room.simulate()

    out = room.mic_array.signals[0]
    out = np.clip(out, -1.0, 1.0)
    return (out * 32767.0).astype(np.int16)


def process_wav(input_path: str | Path, preset_name: str, output_path: str | Path) -> Path:
    """Read a wav, apply room acoustics, write the result. Returns output path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    audio, sr = sf.read(str(input_path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    pcm_i16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)

    processed = apply_room_acoustics(pcm_i16, sr, preset_name)
    sf.write(str(output_path), processed, sr, subtype="PCM_16")
    return output_path
