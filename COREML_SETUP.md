# CoreML Execution Provider Configuration

This project has been configured to use the CoreML execution provider for ONNX Runtime on macOS, providing hardware acceleration using Apple's Neural Engine, GPU, and CPU.

## What Changed

1. **test_onnx.py**: Default execution providers changed from `CUDAExecutionProvider,CPUExecutionProvider` to `CoreMLExecutionProvider,CPUExecutionProvider`
   - CoreML provider options configured for optimal performance:
     - `MLComputeUnits: ALL` - Uses CPU, GPU, and Neural Engine
     - `ModelFormat: MLProgram` - Uses newer ML Program format (macOS 12+)
     - `EnableOnSubgraphs: True` - Enables CoreML on subgraphs

2. **vsr_gui.py**: GUI automatically detects macOS and uses CoreML provider for ONNX models

3. **tools/convert_to_onnx.py**: Verification step now uses CoreML if available

4. **requirements.txt**: Changed from `onnxruntime-gpu` to `onnxruntime` (GPU version not available on macOS)

## Benefits

- **Hardware Acceleration**: Leverages Apple Silicon's Neural Engine for ML operations
- **Better Performance**: CoreML is optimized for Apple hardware
- **Model Caching**: Models are compiled and cached for faster subsequent runs
- **Energy Efficiency**: Neural Engine is more power-efficient than CPU-only execution

## Usage

### Command Line
```bash
# CoreML is now the default on macOS
uv run python test_onnx.py --model_path model.onnx --input video.mp4 --output output.mp4 --video libx264

# You can also explicitly specify providers:
uv run python test_onnx.py --model_path model.onnx --input video.mp4 --output output.mp4 --video libx264 --providers CoreMLExecutionProvider,CPUExecutionProvider
```

### GUI
```bash
# Launch the GUI - CoreML is automatically used on macOS
uv run python vsr_gui.py
```

## Notes

- First run may be slower as CoreML compiles the model
- Compiled models are cached for faster subsequent runs
- Falls back to CPUExecutionProvider if CoreML encounters any issues
- Requires macOS 12+ for ML Program format

## Documentation

For more information about CoreML execution provider:
https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html
