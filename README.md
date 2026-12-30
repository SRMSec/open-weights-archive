# open-weights-archive

Keep an offline copy of open-weight models and the software to run them, sized to the disk space you have.

[Leer en español](README.es.md)

Open models get withdrawn, change license or become unavailable in some places. A copy on your own disk keeps working. You say how much space you can spare, and this script proposes a collection, downloads it, checks it, and leaves a folder that can be used without internet.

```
  #  Purpose               Model                   Download    Memory     Quality  License
  1  8 GB computers        Qwen3.5-9B                6.3 GB    6.3 GB      author  apache-2.0
  2  Search documents      embeddinggemma-2          1.2 GB    1.2 GB           -  apache-2.0
  4  32 GB computers       Qwen4-35B-A3B            36.1 GB   24.6 GB   1564 code  apache-2.0
  9  256 GB computers      GLM-5.3-Flash           200.8 GB  200.8 GB        1475  mit
 12  32 GB computers       Muse-Glimmer-1.5-30B     25.6 GB   25.6 GB        1450  apache-2.0
```

*Part of the proposal for 1 TB on a computer with 32 GB of memory, 30 December 2026.*

## Use

You need Python 3.9 or newer. There is nothing else to install. Download `openweights.py` and run:

```
python3 openweights.py
```

On Windows, use `py openweights.py`. The menu is in English or Spanish, depending on your system. Choose *Create my archive*, say where and how much space, and remove what you do not want from the proposal. If a download is interrupted, open the script again and choose *Resume*.

![Questions the script asks before proposing a collection](docs/setup.en.svg)

![Proposed collection of models and software](docs/plan.en.svg)

## What you get

A folder, or an external disk, that explains itself:

| | |
|---|---|
| `START-HERE.html` | what you have and how to use it, with or without Python |
| `models/` | the models, with their licenses and model cards |
| `software/` | the programs to run them, for the computers you choose |
| `SHA256SUMS` | checksums, which standard tools can read |
| `openweights.py` | this script, so the folder does not depend on this page |

## Software

You choose how much to keep:

- **Everything**, as a backup, with alternatives of each kind.
- **Only what your models need**, with an alternative. This is the default.
- **Nothing.**

| | |
|---|---|
| Run models | llama.cpp (also with CUDA), llamafile, Ollama, KoboldCpp, vLLM, MLX LM |
| Desktop chat | Jan, LM Studio |
| Your documents | AnythingLLM |
| Coding agents | Pi, OpenCode |
| Drivers | NVIDIA, Visual C++ Runtime |

It keeps software for your type of computer, or for Windows, macOS and Linux. vLLM and MLX are kept with Python and every package they need, and only if you also keep original weights, which is what they run. `START-HERE.html` explains how to install and connect each program without internet.

Apps known to download their engine the first time you open them are left out, because they would not work from the archive. A new archive gives software at most a quarter of the space; keeping the previous version of each app can take more.

## Automatic updates

*Automatic updates* adds a weekly task to your system (launchd, systemd or Task Scheduler), without administrator rights. It finishes pending downloads, tells you which models were withdrawn, and brings new models and new versions of the software. You get a system notification if a model is withdrawn or an update fails, and the menu shows how the last run went.

- **Software:** the new version is added and the previous one stays if it fits. Older ones are deleted.
- **Models:** new ones are added while there is space. When it is full you choose: keep everything, or replace superseded models with newer ones of the same size group. A model is only deleted once the new one is complete and checked, so both must fit on the disk for a while, and only if anyone can still download it. Models pinned or added by hand are never replaced.
- **What you leave out** of a proposal, or delete, is not proposed again until you add it by hand or pin it.

![Menu of an existing archive](docs/menu.en.svg)

## Keeping it safe

- **Test it.** *Check my archive* can start a model using only what is in the folder and ask it something. It is better to find a problem while you can still download.
- **Make a second copy.** *Second copy* copies the archive to another disk. If a file is damaged later, it can be recovered from there, even if it is no longer online.
- **Update it.** *Update my archive* tells you which of your models have been withdrawn from Hugging Face and proposes new ones. It does not delete models unless you turn on `renew`, and it does not look for new versions of models you already keep. If you add one again and its files have changed, both versions are kept.

Use a disk formatted as exFAT, NTFS, APFS or ext4. FAT32 cannot hold files over 4 GB, and the script stops before downloading if it finds one.

## How it chooses

There is no fixed list. It asks Hugging Face for the GGUF models of a few known publishers and spreads the space among sizes of computer (8 to 512 GB of memory), starting with yours, plus models for writing code, searching documents and transcribing speech. Within each group it favors variety between the labs that make them, and it orders the models by:

1. **Quality.** First, the votes in [Arena](https://arena.ai/leaderboard), where people compare two answers without knowing which model wrote them. Then, with less weight, benchmarks published on Hugging Face (GPQA, HLE, MMLU-Pro, IFBench, SWE-bench, Terminal-Bench and DeepSWE). Most of those come from the author of the model and nobody has verified them.
2. **Popularity and date.** Recent downloads decide between models of similar quality, or when there is no data. Models with few downloads are left out.

The proposal shows where the quality of each model comes from. Arena hardly includes small models, so for computers with little memory it depends on what the authors publish. The scores are for the original models; the compressed versions saved here lose a little. To choose by popularity only, set `prefer` to `popularity`.

It also saves models too large for your computer, if they fit on the disk, because you may have a better one later. If you prefer only what your computer can run, or models for writing code, choose it when creating the archive. There are few dedicated code models and most need 32 GB of memory or more, so that choice adds some general ones your computer can run and may leave space unused.

This script does not test the models itself. Models for searching documents and transcribing speech are chosen by popularity. You can leave out any of them, pin the ones you want, or add others by hand.

*Download* and *Memory* can differ: some recent models include a large table that llama.cpp can read from disk.

## Command line

```
python3 openweights.py create 500GB --dry-run     # only show the proposal
python3 openweights.py create 500GB --folder /path/to/disk
python3 openweights.py create 2TB --software all --systems all
python3 openweights.py auto on                    # update every week
python3 openweights.py update --yes               # suitable for a scheduled task
python3 openweights.py verify
python3 openweights.py test
python3 openweights.py run qwen
python3 openweights.py copy /path/to/second/disk
python3 openweights.py restore /path/to/second/disk
python3 openweights.py get unsloth/Qwen3.8-27B-GGUF --version UD-Q4_K_XL
python3 openweights.py list --memory 16           # what fits in 16 GB of memory
```

The folder you give to `create` is remembered. `--help` shows the rest.

## Settings

Change them in the menu or with `config KEY VALUE`:

| Key | Default | |
|---|---|---|
| `folder` | `~/open-weights-archive` | where the archive is |
| `language` | `auto` | `auto`, `en`, `es` |
| `memory_gb` | `0` | `0` detects it (video memory, with an NVIDIA card) |
| `focus` | `varied` | `varied` (computers of every size), `mine` (only what this one can run), `code` (for writing code) |
| `prefer` | `quality` | `quality` (Arena and benchmarks) or `popularity` |
| `quality` | `balanced` | `compact`, `balanced`, `high` |
| `results` | `8` | models per list |
| `speed_limit` | `0` | MB per second for downloads; `0` means no limit |
| `notify` | `yes` | system notifications from the automatic updates |
| `keep_free_gb` | `20` | disk space it will not use |
| `vision` | `yes` | include the image module, if there is one |
| `max_age_months` | `12` | hides older chat models |
| `publishers` | `unsloth, ggml-org, lmstudio-community` | in order of preference |
| `pinned` | | repositories always included |
| `software` | `needed` | `all`, `needed`, `none` |
| `renew` | `no` | replace superseded models when updating |
| `systems` | `this` | systems to keep apps for: `this`, `all`, or names such as `windows-x64` |
| `originals` | `no` | also keep original weights, for conversion or fine-tuning |
| `exclude` | `uncensored, abliterated, heretic, medical` | hides models with these words in the name or tags |

For repositories that need permission, accept their terms on Hugging Face and set `HF_TOKEN`. With `GITHUB_TOKEN`, GitHub allows more requests. Each token is only sent to its own site and is not stored.

## Limits

- It depends on Hugging Face, GitHub and the sites that publish each program to create and update the archive, but not to use it.
- GGUF files, plus original weights if you ask for them. No image or video generation models.
- llama.cpp does not publish a build for Macs with Intel chips. There, use llamafile or Jan.
- The software in the archive will age with your operating system. Update it from time to time.
- LM Studio and the NVIDIA driver for Windows are published without a checksum. The archive records the one of the file it received.
- To list the packages of vLLM and MLX it downloads and runs [uv](https://github.com/astral-sh/uv), kept outside the archive.
- Not tested: vLLM and CUDA on an actual NVIDIA card, and opening the desktop apps without internet.
- Do not change the same archive from two computers at once.
- Checksums show that a file is what was published, not that it is safe or good.
- Each model has its own license, which still applies to your copy. Read it before using a model commercially or sharing it.

To mirror complete repositories that you choose yourself, see [model-mirror](https://github.com/xlr8harder/model-mirror) or the official [`hf`](https://huggingface.co/docs/huggingface_hub/guides/cli) command.

## Contributing

Issues and pull requests are welcome. To run the tests: `python3 -m unittest discover -s tests`.

[MIT License](LICENSE). Not affiliated with Hugging Face or with the projects mentioned here.
