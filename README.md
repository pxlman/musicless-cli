# Musicless-CLI
It's a helpful CLI tool for managing and organizing your music collection. With Musicless-CLI, you can easily add, remove, and search for music files in your library. It supports various audio formats and provides a simple interface for users to interact with their music files.
It uses the model with the way of [Newtube musicless](https://github.com/yshalsager/newtube-musicless) so a very thanks to them.
It uses [sherpa-onnx-spleeter-2stems-fp16](https://huggingface.co/csukuangfj/sherpa-onnx-spleeter-2stems-fp16/resolve/main) so very thanks to them.

The command is simple and easy to use. You can run the following command to get started:

```bash
musicless --help

usage: musicless.py [-h] [--serve] [--chunk CHUNK] [--start START] [--lookahead LOOKAHEAD]
                    [--wait WAIT] [--idle IDLE] [--model-dir MODEL_DIR] [--threads THREADS]
                    input output

positional arguments:
  input
  output

options:
  -h, --help            show this help message and exit
  --serve               output is a cache dir; serve an HLS stream on localhost
  --chunk CHUNK         chunk length in seconds (serve mode)
  --start START         start cleaning from this playback time (seconds)
  --lookahead LOOKAHEAD
                        only clean this far ahead of the playhead
  --wait WAIT           max seconds to wait for a chunk being cleaned
  --idle IDLE           exit after this many idle seconds
  --model-dir MODEL_DIR
  --threads THREADS
```
