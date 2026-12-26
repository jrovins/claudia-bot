# Ollama ↔ ComfyUI GPU handoff (local H3 clip renders)
> Official: `../docs/97-local-gpu.md` § GPU hand-off + `../docs/99-failures.md` § Local GPU / Ollama hand-off.


## The problem

Local clip renders run H3 on the render GPUs via ComfyUI. The orchestrator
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

With the service down, nothing can reload the model, so H3 owns the render GPUs for
the whole render. A standalone submit only called `handoff()` (model unload),
leaving the service free to reload → OOM.

## The fix (final: in-code service stop)

The service stop/start now lives **in code** in `comfyui.py`, so a standalone
render no longer needs a bash wrapper:

- `handoff()` runs `sudo systemctl stop ollama` (kills router + `llama-server`),
  then waits for the render GPUs to free. Fallback when there is no systemd/sudo:
  `ollama stop <model>`.
- `restore()` (the pair of `handoff()`) runs `sudo systemctl start ollama` after
  the render — on both the success and the failure path. It is idempotent (a no-op
  when the service is already up), so it is safe to call from a different process
  than the one that ran `handoff()` — which is exactly the standalone clip case
  (`submit` stops the service, the later `poll` restarts it).
- The render flows call `restore()` in a `finally:` / local-`poll` branch:
  `stills.generate` / `stills.generate_jobs`, `yue2.generate`, and the local
  branch of `clips.poll`.
- **Batch** (`slop clip batch`) owns the service lifecycle: it stops the service
  up front, keeps it down between clips (`poll(restore_ollama=False)`), and
  restarts it once at the end. `handoff()` inside each submit sees the service
  already down and just waits for the cards to free.

A standalone render is now just:

```bash
source ~/.claudia/env.sh 2>/dev/null
slop -p <project> clip submit <clip> --yes
slop -p <project> clip poll <clip> --wait 900   # loop until "delivered" or "failed"
```

The orchestrator must **end its turn before launching the render** (with
`bash()`, in the background), so it is idle when `handoff()` stops the service.
The brief connection errors at the end of the hand-off are expected and
recoverable.

### History

The first fix wrapped the render in a bash command (stop → submit → poll loop →
start), mirroring the batch, because the in-code `submit()`/`poll()` did not
stop the service. That delivered `studio-test-1` c01 take 8 (the final clip;
15/15 done). An earlier band-aid was a 30 s sleep in `handoff()` before
`ollama stop <model>`, to let the harness flush in-flight inbox traffic before
the model unloaded; it was dropped once the service stop made the hand-off
clean.

## Notes

- `sudo` is passwordless on this box; `handoff()`/`restore()` rely on that.
- Keep the render GPUs free for H3: no other GPU workload should be running during
  the render window.
