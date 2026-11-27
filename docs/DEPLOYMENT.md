# Deployment Guide

## Production Deployment Checklist

### 1. Environment Setup

#### Local Deployment
```bash
# Clone repository
git clone <repository-url>
cd nlp_project2

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Validate environment
python src/utils/environment.py

# Validate configuration
python src/utils/config_validator.py
```

#### Docker Deployment (Recommended)
```bash
# Build image
docker build -t arabic-audio-system:latest .

# Run container
docker run -d \
  -p 7860:7860 \
  -v $(pwd)/outputs:/app/outputs \
  -v $(pwd)/data/samples:/app/data/samples \
  --name arabic-audio-system \
  arabic-audio-system:latest

# Or use docker-compose
docker-compose up -d
```

### 2. Pre-Deployment Validation

Run the startup validation script:
```bash
python scripts/validate_startup.py
```

This checks:
- Python version >= 3.10
- All dependencies installed
- Model IDs exist on Hugging Face Hub
- Output directories are writable
- Device availability (CPU/GPU)

### 3. Download Datasets (Optional)

```bash
# Download all datasets
python data/download_datasets.py --datasets all --max-samples 100

# Or download specific datasets
python data/download_datasets.py --datasets common_voice xlsum arcd
```

### 4. Build Search Index

```bash
# Build index from ARCD dataset
python scripts/build_search_index.py --source arcd

# Or build from custom documents
python scripts/build_search_index.py --source custom --path data/custom_documents.json
```

### 5. Run Evaluation (Optional but Recommended)

```bash
# Full evaluation with limited samples
python scripts/run_full_evaluation.py --max-samples 50

# Full evaluation on entire test sets (takes hours)
python scripts/run_full_evaluation.py
```

### 6. Start the Application

#### Option A: Gradio Demo (Development)
```bash
python demo/app.py
```
Access at: http://localhost:7860

#### Option B: Docker (Production)
```bash
docker-compose up -d
```
Access at: http://localhost:7860

#### Option C: Direct Pipeline (Script)
```bash
# Single file
python scripts/run_pipeline_demo.py --audio data/samples/example.wav

# Batch processing
python scripts/run_pipeline_demo.py --directory data/samples/
```

## Production Configuration

### Environment Variables

Create a `.env` file:
```bash
# Device configuration
DEVICE=cpu  # or cuda for GPU support

# Logging
LOG_LEVEL=INFO

# Model overrides (optional)
ASR_MODEL=ayoubkirouane/whisper-small-ar
SUMMARIZATION_MODEL=malmarjeh/t5-arabic-text-summarization
EMBEDDING_MODEL=sentence-transformers/LaBSE

# Paths (optional overrides)
OUTPUTS_DIR=./outputs
INDEXES_DIR=./outputs/indexes
```

### Resource Requirements

#### Minimum (CPU-only)
- CPU: 4 cores
- RAM: 8 GB
- Disk: 20 GB (for models and indexes)

#### Recommended (GPU)
- CPU: 8 cores
- RAM: 16 GB
- GPU: NVIDIA GPU with 8+ GB VRAM
- Disk: 50 GB

### Scaling Considerations

For high-volume deployments:
1. **Model Caching**: Pre-download models to avoid cold starts
2. **Index Sharding**: Split FAISS index across multiple servers for large corpora
3. **Load Balancing**: Deploy multiple Gradio instances behind a load balancer
4. **GPU Acceleration**: Use CUDA for faster ASR and summarization

## Monitoring

### Health Checks

```bash
# Docker health check (automatic)
docker inspect arabic-audio-system --format='{{.State.Health.Status}}'

# Manual health check
curl http://localhost:7860/  # Gradio health endpoint
```

### Logs

```bash
# Docker logs
docker logs -f arabic-audio-system

# Local logs (if configured)
tail -f outputs/logs/app.log
```

### Metrics to Monitor

- **ASR**: Word Error Rate (WER), Real-Time Factor (RTF)
- **Summarization**: ROUGE scores, compression ratio
- **Search**: Precision@K, Recall@K, MRR, search latency
- **System**: CPU/Memory usage, disk I/O, model loading time

## Backup and Recovery

### Backups

```bash
# Backup FAISS indexes
tar -czf indexes-backup-$(date +%Y%m%d).tar.gz outputs/indexes/

# Backup transcriptions and summaries
tar -czf outputs-backup-$(date +%Y%m%d).tar.gz outputs/transcriptions/ outputs/summaries/
```

### Recovery

```bash
# Restore indexes
tar -xzf indexes-backup-YYYYMMDD.tar.gz -C outputs/

# Verify index integrity
python -c "from src.search.indexer import FAISSIndexer; import faiss; idx = faiss.read_index('outputs/indexes/arabic_audio_index/index.faiss'); print(f'Index size: {idx.ntotal}')"
```

## Security Considerations

1. **Input Validation**: All user inputs are validated for size and format
2. **Path Traversal Prevention**: File paths are sanitized
3. **Rate Limiting**: Consider implementing rate limits for production APIs
4. **HTTPS**: Use reverse proxy (nginx) with SSL in production
5. **Authentication**: Add authentication if deploying publicly

## Troubleshooting

### Common Issues

**Issue**: Out of Memory (OOM)
- **Solution**: Reduce batch sizes in config, use smaller models, or increase RAM

**Issue**: Model download fails
- **Solution**: Check internet connection, verify Hugging Face Hub is accessible

**Issue**: FAISS index corrupted
- **Solution**: Restore from backup, or rebuild index using `build_search_index.py`

**Issue**: Slow ASR performance
- **Solution**: Use GPU (DEVICE=cuda), or use smaller Whisper model

**Issue**: Gradio won't start
- **Solution**: Check port 7860 is not in use, validate environment

## Performance Optimization

### ASR Optimization
- Use Whisper Small instead of Large for faster inference
- Enable GPU acceleration
- Adjust `max_audio_duration` chunking

### Summarization Optimization
- Reduce `num_beams` from 4 to 2 for faster generation
- Use AraT5 instead of mT5 for Arabic-specific models
- Enable hierarchical summarization only for long texts

### Search Optimization
- Use FAISS IndexIVFFlat instead of IndexFlatIP for large corpora (>100K docs)
- Pre-encode documents during indexing
- Cache frequent queries

## CI/CD Integration

Example GitHub Actions workflow:
```yaml
name: CI
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.10'
      - name: Install dependencies
        run: pip install -r requirements.txt
      - name: Validate environment
        run: python src/utils/environment.py
      - name: Validate config
        run: python src/utils/config_validator.py
      - name: Run tests
        run: pytest tests/ -v
```

## Support

For issues or questions:
1. Check logs in `outputs/`
2. Run validation scripts
3. Review this deployment guide
4. Check architecture documentation in `docs/architecture.md`
