#!/bin/bash
# Benchmark script to compare different ONNX Runtime execution providers
# Usage: ./benchmark_providers.sh <model_path> <input_video> [frames_to_process]

set -e

if [ $# -lt 2 ]; then
    echo "Usage: $0 <model_path> <input_video> [frames_to_process]"
    echo "Example: $0 model.onnx input.mp4 100"
    exit 1
fi

MODEL_PATH="$1"
INPUT_VIDEO="$2"
FRAMES="${3:-50}"  # Default to 50 frames if not specified
WARMUP=5

OUTPUT_DIR="benchmark_results"
mkdir -p "$OUTPUT_DIR"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RESULTS_DIR="${OUTPUT_DIR}/${TIMESTAMP}"
mkdir -p "$RESULTS_DIR"

echo "============================================================"
echo "ONNX Runtime Execution Provider Benchmark"
echo "============================================================"
echo "Model: $MODEL_PATH"
echo "Input: $INPUT_VIDEO"
echo "Frames to process: $FRAMES"
echo "Warmup frames: $WARMUP"
echo "Results directory: $RESULTS_DIR"
echo "============================================================"
echo ""

# Function to run benchmark for a provider
run_benchmark() {
    local provider="$1"
    local provider_name=$(echo "$provider" | tr ',' '_')
    local output_video="${RESULTS_DIR}/output_${provider_name}.mkv"
    local metrics_file="${RESULTS_DIR}/metrics_${provider_name}.json"

    echo "Testing provider: $provider"
    echo "----------------------------------------"

    # Create a temporary video with only the frames we need
    TEMP_INPUT="${RESULTS_DIR}/temp_${provider_name}_input.mkv"
    ffmpeg -i "$INPUT_VIDEO" -vframes "$FRAMES" -c:v libx264 -crf 0 "$TEMP_INPUT" -y -loglevel error

    uv run python test_onnx.py \
        --model_path "$MODEL_PATH" \
        --input "$TEMP_INPUT" \
        --output "$output_video" \
        --video libx264 \
        --crf 18 \
        --providers "$provider" \
        --benchmark \
        --warmup-frames "$WARMUP" \
        --save-metrics "$metrics_file"

    # Clean up temp input
    rm -f "$TEMP_INPUT"

    echo ""
    echo "Completed: $provider"
    echo "Metrics saved to: $metrics_file"
    echo ""
}

# Test CoreML (macOS only)
if [[ "$OSTYPE" == "darwin"* ]]; then
    echo "Testing CoreML Execution Provider..."
    run_benchmark "CoreMLExecutionProvider,CPUExecutionProvider"
fi

# Test CPU Provider
echo "Testing CPU Execution Provider..."
run_benchmark "CPUExecutionProvider"

# Generate comparison report
echo "============================================================"
echo "GENERATING COMPARISON REPORT"
echo "============================================================"

python3 << 'PYTHON_SCRIPT'
import json
import os
import sys
from pathlib import Path

results_dir = sys.argv[1] if len(sys.argv) > 1 else "."

metrics_files = sorted(Path(results_dir).glob("metrics_*.json"))

if not metrics_files:
    print("No metrics files found")
    sys.exit(1)

results = []
for metrics_file in metrics_files:
    with open(metrics_file) as f:
        data = json.load(f)
        provider_name = "_".join(data['providers_active'])
        results.append({
            'provider': provider_name,
            'avg_fps': data['avg_fps'],
            'avg_inference_ms': data['avg_inference_time_ms'],
            'p50_ms': data['p50_inference_ms'],
            'p95_ms': data['p95_inference_ms'],
            'memory_increase_mb': data['memory_increase_mb'],
            'frames': data['frames_processed']
        })

# Sort by FPS (descending)
results.sort(key=lambda x: x['avg_fps'], reverse=True)

# Print comparison table
print("\n" + "="*100)
print("BENCHMARK COMPARISON RESULTS")
print("="*100)
print(f"{'Provider':<40} {'Avg FPS':>10} {'Avg Time':>12} {'P50':>10} {'P95':>10} {'Memory':>12}")
print("-"*100)

for r in results:
    print(f"{r['provider']:<40} {r['avg_fps']:>10.2f} {r['avg_inference_ms']:>10.2f} ms {r['p50_ms']:>8.2f} ms {r['p95_ms']:>8.2f} ms {r['memory_increase_mb']:>10.2f} MB")

print("="*100)

# Calculate speedup
if len(results) > 1:
    baseline = results[-1]  # Slowest (likely CPU)
    print("\nSPEEDUP vs CPU:")
    print("-"*100)
    for r in results:
        if r != baseline:
            speedup = r['avg_fps'] / baseline['avg_fps']
            print(f"{r['provider']:<40} {speedup:>10.2f}x faster")
    print("="*100)

print(f"\nDetailed metrics saved in: {results_dir}")
print("="*100)

PYTHON_SCRIPT

python3 -c "
import json
import os
import sys
from pathlib import Path

results_dir = '$RESULTS_DIR'
metrics_files = sorted(Path(results_dir).glob('metrics_*.json'))

if not metrics_files:
    print('No metrics files found')
    sys.exit(1)

results = []
for metrics_file in metrics_files:
    with open(metrics_file) as f:
        data = json.load(f)
        provider_name = '_'.join(data['providers_active'])
        results.append({
            'provider': provider_name,
            'avg_fps': data['avg_fps'],
            'avg_inference_ms': data['avg_inference_time_ms'],
            'p50_ms': data['p50_inference_ms'],
            'p95_ms': data['p95_inference_ms'],
            'memory_increase_mb': data['memory_increase_mb'],
            'frames': data['frames_processed']
        })

# Sort by FPS (descending)
results.sort(key=lambda x: x['avg_fps'], reverse=True)

# Print comparison table
print('\n' + '='*100)
print('BENCHMARK COMPARISON RESULTS')
print('='*100)
print(f\"{'Provider':<40} {'Avg FPS':>10} {'Avg Time':>12} {'P50':>10} {'P95':>10} {'Memory':>12}\")
print('-'*100)

for r in results:
    print(f\"{r['provider']:<40} {r['avg_fps']:>10.2f} {r['avg_inference_ms']:>10.2f} ms {r['p50_ms']:>8.2f} ms {r['p95_ms']:>8.2f} ms {r['memory_increase_mb']:>10.2f} MB\")

print('='*100)

# Calculate speedup
if len(results) > 1:
    baseline = results[-1]  # Slowest (likely CPU)
    print('\nSPEEDUP vs CPU:')
    print('-'*100)
    for r in results:
        if r != baseline:
            speedup = r['avg_fps'] / baseline['avg_fps']
            print(f\"{r['provider']:<40} {speedup:>10.2f}x faster\")
    print('='*100)

print(f'\nDetailed metrics saved in: {results_dir}')
print('='*100)
"

echo ""
echo "Benchmark complete! Results saved to: $RESULTS_DIR"
