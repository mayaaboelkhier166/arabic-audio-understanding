# OmniASR via WSL (Windows)

OmniASR (`omniASR_LLM_Unlimited_1B_v2`) does not run natively on Windows because `fairseq2` is Linux/macOS only.
Use this WSL path to run OmniASR while keeping your project on `C:`.

## 1) Install WSL + Ubuntu (one-time, admin PowerShell)

```powershell
wsl --install -d Ubuntu
```

Then restart Windows when prompted.

## 2) Verify WSL

```powershell
wsl --status
wsl -l -v
```

Expected: Ubuntu is listed and version is `2`.

## 3) Run project setup inside WSL

From the project root in Windows PowerShell:

```powershell
.\scripts\setup_omniasr_wsl.ps1
```

This wrapper calls:
- `scripts/setup_omniasr_wsl.sh` inside Ubuntu
- creates `.venv-wsl`
- installs requirements
- installs `omnilingual-asr` + `fairseq2`

## 4) Run OmniASR evaluation from Windows

```powershell
.\scripts\run_omniasr_eval_wsl.ps1 `
  -DatasetPath "C:\Users\maboelkhier\Downloads\nlp_project2\data\local\arabic_tts_eval_sample.csv" `
  -MaxSamples 20
```

This executes in WSL:

```bash
bash scripts/run_omniasr_eval_wsl.sh /mnt/c/.../arabic_tts_eval_sample.csv
```

## 5) Optional: keep Hugging Face cache on `E:`

If you already use `E:\hf_cache\huggingface` on Windows, WSL path is:

```bash
/mnt/e/hf_cache/huggingface
```

The WSL run script auto-uses this path when available.

## Troubleshooting

- `WSL is not installed`:
  Run `wsl --install -d Ubuntu` in **admin** PowerShell, then restart.
- `Distro not found`:
  Install Ubuntu from Microsoft Store or run `wsl --install -d Ubuntu`.
- `ffmpeg not found` in WSL:
  `sudo apt update && sudo apt install -y ffmpeg`
- Slow first run:
  Initial model downloads are large; later runs are faster from cache.
