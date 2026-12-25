# Ollama ↔ ComfyUI GPU handoff (local H3 clip renders)
> Official: `../docs/97-local-gpu.md` § GPU hand-off + `../docs/99-failures.md` § Local GPU / Ollama hand-off.


## The problem

Local clip renders run H3 on the two A4000s via ComfyUI. The orchestrator
(this agent) runs on **Ollama**, which keeps its model (`qwen3.8-mtp-draft3`,
~23 GB split across both cards) resident on the same GPUs. If Ollama reloads
the model onto the cards while H3 is loading or sampling, the render OOMs:

```
Allocation on device 1 would exceed allowed memory. (out of memory)
Currently allocated : 1.65 GiB
Requested           : 1.21 GiB
Device limit        : 15.62 GiB
```

`comfyui.py::handoff()` only *unloads* the model (`ollama stop <model>`); it
does **not** stop the Ollama service. The service (router + `llama-server`)
stays up and re-loads the model on the next Ollama request — which is exactly
what happens while the orchestrator is alive and ComfyUI is loading H3. So a
standalone `slop clip submit` OOMs every time.

## Why the batch worked but a standalone submit did not

`slop clip batch` (clips.py) stops the whole service up front and restarts it
at the end:

```python
subprocess.run(["sudo", "systemctl", "stop", "ollama"], ...)   # before the loop
...
subprocess.run(["sudo", "systemctl", "start", "ollama"], ...)   # after the loop
```

With the service down, nothing can reload the model, so H3 owns the A4000s for
the whole render. A standalone submit only called `handoff()` (model unload),
leaving the service free to reload → OOM.

## The fix

Run the render as **one bash command** that mirrors the batch: stop the
Ollama service, submit, poll to completion, then restart the service.

```bash
source ~/.claudia/env.sh 2>/dev/null
sudo systemctl stop ollama
slop -p <project> clip submit <clip> --yes
slop -p <project> clip poll <clip> --wait 900
sudo systemctl start ollama
```

- `sudo systemctl stop ollama` — kills router + `llama-server`, so the model
  cannot reload onto the A4000s during the render.
- `submit` → `handoff()` unloads any lingering model and waits for the cards
  to free (already free once the service is down), then starts ComfyUI and
  enqueues H3.
- `poll --wait 900` blocks until the render lands, downloads the take, and
  tears down ComfyUI.
- `sudo systemctl start ollama` — brings the orchestrator back.

This is what delivered `studio-test-1` c01 take 8 (the final clip; 15/15 done).

## The 30 s handoff delay

`handoff()` sleeps **30 s** before `ollama stop <model>` (was 5 s). The
orchestrator runs on Ollama, so stopping the model mid-turn can drop the
connection before the harness has collected pending inbox messages, leaving
them unprocessed (permanent connection errors). The 30 s window lets the
harness flush any in-flight inbox traffic before the model is unloaded.

## Notes

- The in-code `submit()`/`poll()` intentionally do **not** stop the service
  themselves — the orchestrator is running on it, so doing so from inside the
  Python process would break its own connection. The service stop/start lives
  in the bash wrapper (or in `batch()`, which runs as its own process).
- `sudo` is passwordless on this box; the wrapper relies on that.
- Keep the A4000s free for H3: no other GPU workload should be running during
  the render window.
