# open-weights-archive

Keep an offline copy of open-weight models and the software to run them, sized to the disk space you have.

[Leer en español](README.es.md)

Open models get withdrawn, change license or become unavailable in some places. A copy on your own disk keeps working. You say how much space you can spare, and this script proposes a collection, downloads it, checks it, and leaves a folder that can be used without internet.

```
  #  Purpose               Model                             Download    Memory  License
  1  8 GB computers        Qwen3.5-9B                          6.3 GB    6.3 GB  apache-2.0
  2  Search documents      embeddinggemma-2                    1.2 GB    1.2 GB  apache-2.0
  4  32 GB computers       Qwen4-35B-A3B                      36.1 GB   24.6 GB  apache-2.0
  9  256 GB computers      GLM-5.3-Flash                     200.8 GB  200.8 GB  mit
 11  Writing code          Laguna-S-2.1                       48.4 GB   48.4 GB  openmdw-1.1
```

*Part of the proposal for 1 TB on a computer with 32 GB of memory, 30 December 2026.*

## Use

You need Python 3.9 or newer. There is nothing else to install. Download `openweights.py` and run:

```
python3 openweights.py
```

On Windows, use `py openweights.py`. The menu is in English or Spanish, depending on your system. Choose *Create my archive*, say where and how much space, and remove what you do not want from the proposal. If a download is interrupted, open the script again and choose *Resume*.

## What you get

A folder, or an external disk, that explains itself:

| | |
|---|---|
| `START-HERE.html` | what you have and how to use it, with or without Python |
| `models/` | the models, with their licenses and model cards |
| `software/` | llama.cpp for Windows, Linux and Macs with Apple chips, and Jan for your system |
| `SHA256SUMS` | checksums, which standard tools can read |
| `openweights.py` | this script, so the folder does not depend on this page |

## Keeping it safe

- **Test it.** *Check my archive* can start a model using only what is in the folder and ask it something. It is better to find a problem while you can still download.
- **Make a second copy.** *Second copy* copies the archive to another disk. If a file is damaged later, it can be recovered from there, even if it is no longer online.
- **Update it.** *Update my archive* tells you which of your models have been withdrawn from Hugging Face and proposes new ones. It does not replace or delete what you have, and it does not look for new versions of models you already keep. If you add one again and its files have changed, both versions are kept.

Use a disk formatted as exFAT, NTFS, APFS or ext4. FAT32 cannot hold files over 4 GB, and the script stops before downloading if it finds one.

## How it chooses

There is no fixed list. It asks Hugging Face for the GGUF models of a few known publishers and spreads the space among sizes of computer (8 to 512 GB of memory), starting with yours, plus models for writing code, searching documents and transcribing speech. Within each group it looks at recent downloads and date, and it favors variety between the labs that make them.

It also saves models too large for your computer, if they fit on the disk, because you may have a better one later.

This is a filter by popularity and size. It does not test how good the models are. You can leave out any of them, pin the ones you want, or add others by hand.

*Download* and *Memory* can differ: some recent models include a large table that llama.cpp can read from disk.

## Command line

```
python3 openweights.py create 500GB --dry-run     # only show the proposal
python3 openweights.py create 500GB --folder /path/to/disk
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
| `quality` | `balanced` | `compact`, `balanced`, `high` |
| `results` | `8` | models per list |
| `keep_free_gb` | `20` | disk space it will not use |
| `vision` | `yes` | include the image module, if there is one |
| `max_age_months` | `12` | hides older chat models |
| `publishers` | `unsloth, ggml-org, lmstudio-community` | in order of preference |
| `pinned` | | repositories always included |
| `systems` | `this` | systems to keep apps for: `this`, `all`, or names such as `windows-x64` |
| `apps` | `llamacpp, jan` | also `ollama`, `koboldcpp`, `unsloth`, `anythingllm`, `opencode`, `llamaswap` |
| `originals` | `no` | also keep original weights, for conversion or fine-tuning |
| `exclude` | `uncensored, abliterated, heretic, medical` | hides models with these words in the name or tags |

For repositories that need permission, accept their terms on Hugging Face and set `HF_TOKEN`. With `GITHUB_TOKEN`, GitHub allows more requests. Each token is only sent to its own site and is not stored.

## Limits

- It depends on Hugging Face and GitHub to create and update the archive, but not to use it.
- GGUF files, plus original weights if you ask for them. No image or video generation models.
- llama.cpp does not publish a build for Macs with Intel chips. There, use Jan to open the models.
- The software in the archive will age with your operating system. Update it from time to time.
- Do not change the same archive from two computers at once.
- Checksums show that a file is what was published, not that it is safe or good.
- Each model has its own license, which still applies to your copy. Read it before using a model commercially or sharing it.

To mirror complete repositories that you choose yourself, see [model-mirror](https://github.com/xlr8harder/model-mirror) or the official [`hf`](https://huggingface.co/docs/huggingface_hub/guides/cli) command.

## Contributing

Issues and pull requests are welcome. To run the tests: `python3 -m unittest discover -s tests`.

[MIT License](LICENSE). Not affiliated with Hugging Face or with the projects mentioned here.
