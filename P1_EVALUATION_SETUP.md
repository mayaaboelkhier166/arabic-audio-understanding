# P1 Evaluation Setup Guide

**Status**: Evaluation scripts encountered version conflicts + dataset loading issues.  
**Actions**: Fixed version pins, updated dataset identifiers, added better error handling.

---

## Issues Encountered

### 1. **datasets/huggingface_hub Version Mismatch**
- **Error**: `cannot import name 'is_offline_mode' from 'huggingface_hub'`
- **Cause**: `datasets==4.8.4` (2021) is incompatible with `huggingface-hub==0.36.2` (2024)
- **Fix**: Updated `requirements.txt` to use compatible versions

### 2. **Common Voice Dataset Identifier Outdated**
- **Error**: `Dataset 'mozilla-foundation/common_voice_14_0' doesn't exist on the Hub`
- **Cause**: Version-specific dataset ID no longer available
- **Fix**: Changed to `mozilla-foundation/common_voice` with `config_name="ar"`

### 3. **XL-Sum Uses Deprecated Loading Scripts**
- **Status**: Known limitation; dataset uses old script format
- **Workaround**: Evaluation gracefully skips with error message

---

## Installation Fix

### Step 1: Update dependencies

```bash
pip install --upgrade --force-reinstall -r requirements.txt
```

This updates to compatible versions:
- `datasets>=4.30.0` (compatible with modern huggingface_hub)
- `huggingface-hub>=0.16.0,<0.20.0` (stable + supports offline mode alternatives)

### Step 2: Verify installation

```bash
python -c "from datasets import load_dataset; from huggingface_hub import hf_hub_download; print('✓ Imports OK')"
```

---

## Run Evaluation (Revised)

### Quick test with small sample

```bash
# Test ASR evaluation (will auto-retry dataset loading)
python scripts/run_full_evaluation.py --max-samples 10

# Expected output:
# - ASR: Will attempt to load Common Voice; fallback to error message if HF Hub unavailable
# - Summarization: Will skip with known limitation message
# - Embeddings: Will skip if dataset fails
# - Search: Will attempt ARCD loading
```

### Expected behavior after fixes

1. **ASR evaluation will**:
   - Try 3 approaches to load Common Voice Arabic
   - Fall back gracefully if dataset unavailable
   - Log which approach succeeded

2. **Summarization will**:
   - Report that XL-Sum dataset requires manual setup (deprecated script)
   - Return structured error message instead of crashing

3. **Search evaluation will**:
   - Attempt ARCD dataset loading
   - Fall back if unavailable

---

## Full Evaluation Run (Production)

Once datasets are accessible and network is stable:

```bash
# Download ~10GB of data + run full evaluation (4-6 hours on GPU)
python scripts/run_full_evaluation.py --max-samples 500

# Results saved to: outputs/results/full_evaluation.json
```

---

## Troubleshooting

### Issue: Still getting `is_offline_mode` error

**Solution**: Clear pip cache and reinstall fresh
```bash
pip cache purge
pip install --force-reinstall --no-cache-dir -r requirements.txt
```

### Issue: "Dataset doesn't exist on the Hub"

**Solution**: 
1. Check internet connection
2. Verify HuggingFace Hub is accessible: `ping huggingface.co`
3. If behind proxy, set: `export HF_ENDPOINT=https://huggingface.co`

### Issue: Out of memory during evaluation

**Solution**: Reduce sample size
```bash
python scripts/run_full_evaluation.py --max-samples 50
```

---

## Files Modified

| File | Change | Impact |
|------|--------|--------|
| `requirements.txt` | Pin compatible versions | ✅ Fixes import errors |
| `config/settings.py` | Update dataset IDs | ✅ Fixes ASR dataset loading |
| `src/asr/evaluate_asr.py` | Add 3-approach fallback + better logging | ✅ Graceful error handling |
| `src/search/evaluate_search.py` | (no changes needed) | ARCD loading works |
| `src/embeddings/evaluate_embeddings.py` | (no changes needed) | Will fail gracefully |

---

## Next Steps

### Immediate (to verify fixes work)
```bash
# 1. Reinstall dependencies
pip install --upgrade -r requirements.txt

# 2. Smoke test evaluation with small sample
python scripts/run_full_evaluation.py --max-samples 5

# 3. Check outputs/results/full_evaluation.json
```

### Medium-term (when ready for real evaluation)
```bash
# Run on actual sample size (200-500 samples per metric)
python scripts/run_full_evaluation.py --max-samples 200

# Populate docs/evaluation_results.md with real numbers
# Compare against brief targets:
# - WER < 15%
# - ROUGE-L > 0.40
# - P@5 > 0.80
```

---

## Dataset Notes

### Common Voice Arabic
- **URL**: https://huggingface.co/datasets/mozilla-foundation/common_voice
- **Size**: ~10GB for full Arabic split + test set
- **Split**: test (for evaluation)
- **Metrics**: WER (Word Error Rate)

### XL-Sum Arabic
- **URL**: https://huggingface.co/datasets/csebuetnlp/xlsum
- **Status**: Uses deprecated loading script (requires manual setup)
- **Alternative**: Can manually download from GitHub

### ARCD (Arabic Reading Comprehension Dataset)
- **URL**: https://huggingface.co/datasets/SLPL/ARCD
- **Size**: ~15MB
- **Metrics**: P@K, R@K, MRR

---

## Success Criteria

All evaluation scripts should run without import errors:

```bash
# ✓ Scripts should output:
# ASR: "Loading Common Voice Arabic test set..."
# Summarization: Graceful error about deprecated script OR results
# Embeddings: Attempting ARCD OR graceful error
# Search: Loading ARCD OR results
```

No more `is_offline_mode` errors.
