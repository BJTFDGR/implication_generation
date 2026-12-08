# Human-scale AI Chatbot

This machine hosts the Python backend and local GPU models. The public interface
uses a minimal chat layout and shows Thinking → Aligning → Responding while a
request runs. Completed messages contain only the final answer.

## Models

- Dialogue: **Llama 3.2 3B Instruct**, BF16, with Llama chat tokens. The final
  rewrite uses the repository's user/assistant format and assistant reply prefix.
- Alignment: **Llama 3.2 1B Base**, separately full-parameter fine-tuned on the
  project's Light and Fusion datasets (2,000 examples each; 10 epochs).
- Choose **Light** or **Fusion** from the dropdown in the message box; Light
  is the default. Each chat keeps its selection. Both checkpoints contain full
  weights and are loaded without LoRA. Model paths and revisions are in `assistant_config.json`.
- All model operations use physical GPU 1 (`CUDA_VISIBLE_DEVICES=1`).

See [method and provenance](docs/METHOD.md) and [deployment verification](docs/DEPLOYMENT.md). The About benchmark tables are the
owner-supplied project results, not a fresh evaluation of these checkpoints.

## Running

```bash
.venv/bin/python check_setup.py --files-only
.venv/bin/python manage.py start
.venv/bin/python manage.py status
```

Keep the existing public tunnel. If it is not running:

```bash
.venv/bin/python manage.py tunnel
```

Append `/human-scale-chatbot-education` to the URL in `run/url.txt`.
The tunnel forwards to `127.0.0.1:8766`. Quick Tunnel hostnames are assigned
randomly; a stable custom hostname requires a configured domain.

To restart the backend without changing the public URL:

```bash
.venv/bin/python manage.py stop --server-only
.venv/bin/python manage.py start
```

Processes survive terminal exit but do not automatically start after reboot.

## Checks

```bash
.venv/bin/python -m unittest discover -v
.venv/bin/python browser_check.py --url PUBLIC_OR_LOCAL_ORIGIN
```

Use `browser_controls_check.py --url PUBLIC_OR_LOCAL_ORIGIN` to verify both
model choices and New chat while another response is running. Up to two requests
per browser session can run or wait; inference is processed sequentially.

The browser check submits one real request, checks the three stages and final
answer, verifies all metric values, and checks desktop plus 390/320px layouts.
`--ui-only` simulates replies in that browser to test progress and error recovery;
it is not evidence of model inference.

## Storage and previous version

Requests and full internal model results remain in private local SQLite storage
at `data/second-look.sqlite3`. Only the final answer is exposed to the requesting
browser. Cookies isolate result access between visitors. Browser results expire
after ten minutes; local records remain until the owner removes them.

The previous source/configuration is preserved in
`run/before-human-scale-20261111.tar.gz`. Previous model weights and experiment
results remain available. The original supplied ZIP remains unchanged.
