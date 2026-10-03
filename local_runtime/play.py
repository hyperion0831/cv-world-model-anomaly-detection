"""Local keyboard interface for the original Interactive World Simulator PushT model."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
import time
import traceback

import pygame

from .recording import KEY_ORDER, TrajectoryRecorder

ROOT = Path(__file__).resolve().parents[1]
BG, PANEL, TEXT, MUTED = (14, 20, 31), (24, 34, 49), (234, 240, 249), (163, 181, 203)
ACCENT, RED = (49, 173, 155), (212, 75, 91)


def make_runtime(episode):
    from .pusht_runtime import PushTRuntime
    return PushTRuntime(ROOT, episode=episode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", type=int, default=0, choices=range(5))
    args = parser.parse_args()
    pygame.init()
    screen = pygame.display.set_mode((1024, 708))
    pygame.display.set_caption("CV Course Project - PushT")
    # This window has no text fields. Disable SDL text input so an active IME
    # cannot consume movement keys as a Chinese composition.
    pygame.key.stop_text_input()
    if os.environ.get("IWS_DEBUG_EVENTS") == "1":
        pygame.event.set_allowed(pygame.SYSWMEVENT)
    ime_handle, ime_api, window_handle = None, None, None
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        window_handle = pygame.display.get_wm_info()["window"]
        ime_api = ctypes.WinDLL("imm32", use_last_error=True)
        ime_api.ImmAssociateContext.argtypes = [wintypes.HWND, wintypes.HANDLE]
        ime_api.ImmAssociateContext.restype = wintypes.HANDLE
        # Detach IME only for this control-only window; restore it on exit.
        # This does not change the user's input language or system preferences.
        ime_handle = ime_api.ImmAssociateContext(window_handle, None)
    # Load explicit font files: some Windows font registries contain non-string
    # entries that pygame.SysFont cannot enumerate.
    font_dir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    regular = str(font_dir / "segoeui.ttf") if (font_dir / "segoeui.ttf").is_file() else None
    bold = str(font_dir / "segoeuib.ttf") if (font_dir / "segoeuib.ttf").is_file() else regular
    font = pygame.font.Font(regular, 21)
    small = pygame.font.Font(regular, 17)
    tiny = pygame.font.Font(regular, 14)
    heading = pygame.font.Font(bold, 30)
    clock = pygame.time.Clock()
    runtime, recorder = None, None
    status = "Loading PushT model on your GPU..."
    saved = "Recordings are saved in the project / recordings folder."
    fatal = None
    steps = 0
    executor = ThreadPoolExecutor(max_workers=1)
    pending = executor.submit(make_runtime, args.episode)
    buttons = {"record": pygame.Rect(580, 404, 416, 48), "reset": pygame.Rect(580, 466, 198, 46), "next": pygame.Rect(798, 466, 198, 46)}
    movement_buttons = {
        key: pygame.Rect(580 + (index % 4) * 108, 128 + (index // 4) * 58, 92, 38)
        for index, key in enumerate(KEY_ORDER)
    }

    def text(value, xy, color=TEXT, face=font):
        screen.blit(face.render(value, True, color), xy)

    def stop_recording():
        nonlocal recorder, saved
        if recorder:
            path = recorder.close()
            saved = "Saved: " + str(path.relative_to(ROOT))
            print(saved, flush=True)
            recorder = None

    def command(name):
        nonlocal recorder, status, steps
        if runtime is None or fatal:
            return
        if name == "record":
            if recorder:
                stop_recording()
            else:
                recorder = TrajectoryRecorder(ROOT / "recordings", runtime.frame, {
                    "source": "Interactive World Simulator official PushT checkpoint",
                    "episode": runtime.episode,
                    "seed": 42,
                    "initial_action": runtime.action.tolist(),
                    "initial_normalized_action": runtime.normalized_action.tolist(),
                    "model_step_at_recording_start": steps,
                    "preview_fps": 10,
                    "preview_timing": "constant rate for viewing; use HDF5 timestamps for analysis",
                })
                print("Recording: " + str(recorder.path), flush=True)
        elif name in ("reset", "next"):
            stop_recording()
            episode = (runtime.episode + 1) % 5 if name == "next" else runtime.episode
            runtime.reset(episode)
            steps = 0
            status = "Ready - click this window and use WASD / IJKL."

    running = True
    try:
        while running:
            tapped = set()
            for event in pygame.event.get():
                if os.environ.get("IWS_DEBUG_EVENTS") == "1" and event.type in (pygame.KEYDOWN, pygame.KEYUP, pygame.TEXTINPUT):
                    print("UI_EVENT", event, flush=True)
                if os.environ.get("IWS_DEBUG_EVENTS") == "1" and event.type == pygame.SYSWMEVENT and getattr(event, "msg", 0) in (0x100, 0x101, 0x102, 0x104, 0x105, 0x10D, 0x10F):
                    print("NATIVE_KEY_EVENT", event, flush=True)
                if event.type == pygame.WINDOWFOCUSGAINED:
                    pygame.key.stop_text_input()
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        command("record")
                    elif event.key == pygame.K_SPACE:
                        command("reset")
                    elif event.key == pygame.K_n:
                        command("next")
                    else:
                        name = pygame.key.name(event.key)
                        if name in KEY_ORDER:
                            tapped.add(name)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    for key, rect in movement_buttons.items():
                        if rect.collidepoint(event.pos):
                            tapped.add(key)
                    for name, rect in buttons.items():
                        if rect.collidepoint(event.pos):
                            command(name)
            if not running:
                break
            if pending and pending.done():
                try:
                    runtime = pending.result()
                    status = "Ready - click this window and use WASD / IJKL."
                    print("READY: CV Course Project - PushT", flush=True)
                except Exception as error:
                    traceback.print_exc()
                    fatal = str(error)
                    status = "Unable to load model. See logs / pusht.log."
                pending = None
            if runtime and not fatal and pygame.key.get_focused():
                held = pygame.key.get_pressed()
                keys = {key for key in KEY_ORDER if held[pygame.key.key_code(key)]} | tapped
                if keys:
                    try:
                        started_unix, started_monotonic = time.time(), time.perf_counter()
                        frame = runtime.step(keys)
                        finished_monotonic, finished_unix = time.perf_counter(), time.time()
                        steps += 1
                        if recorder:
                            recorder.append(frame, runtime.action, runtime.normalized_action, keys, started_unix, finished_unix, started_monotonic, finished_monotonic)
                    except Exception as error:
                        traceback.print_exc()
                        stop_recording()
                        fatal = str(error)
                        status = "Model error. See logs / pusht.log."
            screen.fill(BG)
            text("CV Course Project", (24, 20), face=heading)
            text("PushT interaction & recording", (580, 29), MUTED)
            pygame.draw.rect(screen, PANEL, (24, 80, 528, 528), border_radius=10)
            if runtime:
                frame = runtime.frame
                surface = pygame.image.frombuffer(frame.tobytes(), (frame.shape[1], frame.shape[0]), "RGB")
                screen.blit(pygame.transform.scale(surface, (512, 512)), (32, 88))
            else:
                text("Loading the world model..." if not fatal else "Startup failed", (110, 322), MUTED)
            text("HOLD KEYS TO MOVE / CLICK TO STEP", (580, 86), ACCENT, small)
            text("Left arm", (580, 106), MUTED, small)
            text("Right arm", (580, 166), MUTED, small)
            for key, rect in movement_buttons.items():
                pygame.draw.rect(screen, PANEL, rect, border_radius=5)
                rendered = font.render(key.upper(), True, TEXT)
                screen.blit(rendered, rendered.get_rect(center=rect.center))
            text("R              Start / stop recording", (580, 226))
            text("Space       Reset current scene", (580, 256))
            text("N              Next starting scene", (580, 294))
            text("Esc           Save & close", (580, 332))
            for name, rect in buttons.items():
                active = name == "record" and recorder is not None
                color = RED if active else ACCENT if name == "record" else PANEL
                pygame.draw.rect(screen, color, rect, border_radius=7)
                label = {"record": "Stop recording & save [R]" if active else "Start recording [R]", "reset": "Reset [Space]", "next": "Next scene [N]"}[name]
                rendered = font.render(label, True, TEXT)
                screen.blit(rendered, rendered.get_rect(center=rect.center))
            if runtime:
                text(f"Scene {runtime.episode + 1}/5   |   Steps: {steps}", (580, 542), MUTED, small)
                if runtime.last_step_seconds:
                    text(f"Last model step: {runtime.last_step_seconds * 1000:.0f} ms", (580, 570), MUTED, small)
            if recorder:
                text(f"RECORDING  -  {recorder.count} transitions", (24, 620), RED)
            else:
                text(status, (24, 620), ACCENT if runtime and not fatal else MUTED, small)
            text(saved[:114], (24, 653), MUTED, small)
            text("The simulation pauses when no movement key is pressed.", (24, 682), MUTED, tiny)
            pygame.display.flip()
            clock.tick(10)
    finally:
        stop_recording()
        executor.shutdown(wait=True, cancel_futures=True)
        if ime_api is not None and ime_handle:
            ime_api.ImmAssociateContext(window_handle, ime_handle)
        pygame.quit()
    return 1 if fatal else 0


if __name__ == "__main__":
    sys.exit(main())
