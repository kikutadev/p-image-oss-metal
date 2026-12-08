# P-Image-OSS Metal

Apple Silicon向けのRust / Metal画像生成エンジンです。

[English](README.md) · [使い方](#インストール)

M1 Max · 32 GiB · 3456 × 2304 · 8ステップ

[![外部MLXとの物理メモリ比較](assets/readme-hero.ja.svg)](docs/benchmarks.md#external-mlx-baseline)

[![外部MLXとの生成時間比較](assets/readme-mlx.ja.svg)](docs/benchmarks.md#external-mlx-baseline)

Q4同士は同一のDiT重みを使用し、INT8とは量子化方式が異なります。[Q4](docs/benchmarks.md#matched-q4-external-baseline) · [INT8](docs/benchmarks.md#anionex-int8-external-baseline) · [Metalの設定と画質](docs/benchmarks.md#native-metal-speed-and-memory-profiles)

## Metal専用カーネル

[![演算融合とバッファ再利用](assets/readme-engine.ja.svg)](docs/research-history.md#current-wide-n-fc1-fusion-and-attention-staging)

- [Q4タイル変換](docs/research-history.md#tile-local-q4-fragment-weight-preparation)
- [Wide-N SIMD行列積](docs/benchmarks.md#qualified-wide-n-production-fragment-kernel)
- [VAE分割デコード](docs/research-history.md#vae-tile-locality-and-774mp-batch-comparison)

## インストール

macOS 14以降 · Rust安定版（2024 edition対応） · macOS開発ツール · [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) · 空き容量約63 GiB + 作業領域

[モデルライセンス](#ライセンス)を確認してから実行してください。

```sh
git clone https://github.com/kikutadev/p-image-oss-metal.git
cd p-image-oss-metal
cargo install --path . --locked
p-image-oss-metal setup --model q4 --accept-license
p-image-oss-metal generate "A snowy forest" --preset q4-fast --size 1664x2432 --seed 42 -o forest.png
```

[CLI・モデル設定](docs/DEVELOPMENT.md#runtime-options) · [開発への参加](CONTRIBUTING.md)

## ライセンス

コード：[MIT](LICENSE) · [第三者コードの表記](third-party/NOTICE.md)

モデルは別途ダウンロードします。モデル・変換・生成物には、地域・用途の制限を含む[P-Image-OSSのライセンス](https://huggingface.co/PrunaAI/P-Image-OSS/blob/e6030847022639fea1ca0a52cf7f945ba5ae8d07/LICENSE)と[Comfyチェックポイントのライセンス](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy/blob/177745a635feb2f0adf3db3693297cb63fea3dda/LICENSE)が適用されます。
