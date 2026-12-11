![P-Image-OSS Metal：同じQ4のDiT重みでPhosphene MLX Stream比の物理メモリ65%削減、生成時間32%短縮](assets/showcase/hero.png)

# P-Image-OSS Metal

Apple Silicon向けのRust / Metal画像生成エンジンです。

[English](README.md) · [使い方](#インストール)

## ベンチマーク

M1 Max · 32 GiB · 3456 × 2304 · 8ステップ

[![外部MLXとの物理メモリ比較](assets/readme-hero.ja.svg)](docs/benchmarks.md#external-mlx-baseline)

[![外部MLXとの生成時間比較](assets/readme-mlx.ja.svg)](docs/benchmarks.md#external-mlx-baseline)

Q4同士は同一のDiT重みを使用し、INT8とは量子化方式が異なります。[Q4](docs/benchmarks.md#matched-q4-external-baseline) · [INT8](docs/benchmarks.md#anionex-int8-external-baseline) · [Metalの設定と画質](docs/benchmarks.md#native-metal-speed-and-memory-profiles)

## 推論エンジンの最適化

MLXやPyTorchに依存せず、50層のDiTをブロック単位で読み込み、GPUバッファを再利用します。モデル全体をメモリに保持する必要はありません。

![5つの実装最適化と実測値](assets/readme-engine.ja.svg)

- [Q4重み変換](docs/research-history.md#tile-local-q4-fragment-weight-preparation)：64×64タイル内で展開とNEON転置を完結させます。
- [SIMD行列積](docs/research-history.md#barrier-free-simd-fragment-projection)：レーン単位のデータ配置でK8ごとのスレッドグループ同期を省きます。
- [QKV・RoPE](docs/research-history.md#grouped-qkv-normalization-and-rotary-reuse)：4つのSIMDグループとレーン間シャッフルで正規化・回転演算を並列化します。
- [FC1・SwiGLU](docs/research-history.md#current-wide-n-fc1-fusion-and-attention-staging)：演算を融合し、使用期間が重ならない中間バッファを共有します。
- [VAEデコード](docs/research-history.md#vae-direct-positional-weight-reads)：重みをファイルからMetalバッファへ直接読み込みます。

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

## ComfyUI

ネイティブ実行ファイルをビルドし、このリポジトリの `comfyui_p_image_metal` を ComfyUI の `custom_nodes` にシンボリックリンクしてください。再起動して[サンプルワークフロー](comfyui_p_image_metal/workflows/generate.json)を読み込めます。

ネイティブ8ステップ推論を使用し、Q4 Fast・Q4 Low Memory・BF16を選択して標準IMAGEバッチを出力します。[導入手順と制限](docs/comfyui.md)。

## ライセンス

コード：[MIT](LICENSE) · [第三者コードの表記](third-party/NOTICE.md)

モデルは別途ダウンロードします。モデル・変換・生成物には、地域・用途の制限を含む[P-Image-OSSのライセンス](https://huggingface.co/PrunaAI/P-Image-OSS/blob/e6030847022639fea1ca0a52cf7f945ba5ae8d07/LICENSE)と[Comfyチェックポイントのライセンス](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy/blob/177745a635feb2f0adf3db3693297cb63fea3dda/LICENSE)が適用されます。
