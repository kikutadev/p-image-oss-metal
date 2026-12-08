# P-Image-OSS Metal

Apple Silicon向けの画像生成エンジンです。GPUカーネルとメモリ管理をRust / Metalで独自実装しています。

[English](README.md) · [インストール](#インストール) · [計測データ](docs/benchmarks.md)

[![8MP BF16のピーク物理メモリ3.26 GiB](assets/readme-hero.ja.svg)](docs/benchmarks.md#full-generation)

## メモリと速度

[![4MP Q4のピーク物理メモリ比較](assets/native-performance.ja.svg)](docs/benchmarks.md#current-4mp-metal-vs-mlx)

[![8MP Q4の生成時間比較](assets/readme-mlx.ja.svg)](docs/benchmarks.md#8mp-metal-vs-mlx)

[全設定のメモリ・RSS・生成時間・測定条件](docs/benchmarks.md)

## Metal専用の最適化

[![FC1とSwiGLUの演算融合・バッファ再利用](assets/readme-engine.ja.svg)](docs/research-history.md#current-wide-n-fc1-fusion-and-attention-staging)

- Q4重み変換：タイル単位の処理で最大一時領域を1.75 MiBから8 KiBに削減。
- Wide-N SIMD行列積：GPUの同期とレジスタ配置を最適化。
- VAE分割デコード：4MP復号時のピーク物理メモリ0.61 GiB。

[実装](docs/DEVELOPMENT.md#source-layout) · [最適化の詳細](docs/research-history.md)

## インストール

Apple Silicon · macOS 14以降（Metal Shading Language 3.1） · Rust安定版（2024 edition対応） · macOS開発ツール · [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)

モデル一式に約52 GiB、Q4への変換に追加で約11 GiBと、ダウンロード・ビルド用の空き容量が必要です。[モデルライセンス](#ライセンス)を確認してから実行してください。

```sh
git clone https://github.com/kikutadev/p-image-oss-metal.git
cd p-image-oss-metal
cargo install --path . --locked
p-image-oss-metal setup --model q4 --accept-license
p-image-oss-metal setup --model q4 --verify-only
```

セットアップでは固定リビジョンのBF16を取得し、元の重みを残したままQ4に変換します。BF16のみ使う場合は `setup --model bf16 --accept-license` を実行してください。既存の互換モデルは `P_IMAGE_MODEL_DIR` または `--model-dir DIR` で指定できます。`hf` がPATHにない場合は `P_IMAGE_HF_CLI` で指定できます。

## CLI

```sh
p-image-oss-metal generate "A snowy forest" --preset q4-fast --size 1664x2432 --seed 42 -o forest.png
p-image-oss-metal presets
p-image-oss-metal benchmarks
p-image-oss-metal gallery list
```

latentを保存して、より大きな画像に描き込みます。

```sh
p-image-oss-metal generate "A snowy forest" --preset bf16 --save-latent
p-image-oss-metal refine GALLERY_ID "A snowy forest" --preset bf16 --scale 2 --steps 1
```

[その他の設定・動作条件](docs/DEVELOPMENT.md#runtime-options)

## 開発

[開発ガイド](docs/DEVELOPMENT.md) · [開発への参加](CONTRIBUTING.md) · [計測データ](docs/benchmarks.md)

## ライセンス

コード：[MIT](LICENSE) · [第三者コードの表記](third-party/NOTICE.md)

モデルは別途ダウンロードします。モデル・変換・生成物には、地域・用途の制限を含む[P-Image-OSSのライセンス](https://huggingface.co/PrunaAI/P-Image-OSS/blob/e6030847022639fea1ca0a52cf7f945ba5ae8d07/LICENSE)と[Comfyチェックポイントのライセンス](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy/blob/177745a635feb2f0adf3db3693297cb63fea3dda/LICENSE)が適用されます。
